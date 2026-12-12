# SI Appendix | Josephson contrast in Bi-2212

## 1. Structural reference and electronic inputs

We report holes per planar Cu. Sections 1–3 give common inputs. Sections 4–7 treat simpler models. The main calculation is in sections 8–17. We use the main article's reference numbers. The two copies of ref. 1 in the supplied collection are one study. The preprint includes supplementary figures absent from the local copies. Our digital analysis uses the PDF specified by SHA-256 in `digitize.py`. It is an analysis of rendered data, with no access to the underlying microscope grids. We use the spatial data for cross-checks and do not treat different panels of the same field as independent experiments.

**Coordinates.** We decode the unannotated embedded images and their color bars using Poppler. We locate the structural peak in Fig. 4b of ref. 1 in a search window of 6 to 10 vertical cycles and fewer than three transverse cycles. Its integer maximum is at seven vertical cycles. We retain the positive-frequency lobe with a Gaussian of standard deviation 0.15 times the peak frequency and take its complex phase. For the wavelength check we independently refine the modulation and both Bragg peaks by direct Fourier evaluation in steps of 0.05 cycles. Inverting the two-column matrix of Bragg vectors yields components (0.0995, 0.1051) without a taper, (0.0975, 0.0987) with a Hann window and (0.0926, 0.0911) with a squared Hann window. The latter window weights the center heavily. We use $Q=(q,q)2\pi/a$ with $q=0.10$ for the principal calculation. A 26 Å period and a 3.8 Å planar Cu spacing imply $q≈0.103$. The value 0.15 per component gives a different period in this basis.

**Image harmonics.** Fits include an intercept, centered horizontal and vertical position and both quadratures at the fundamental and second harmonic. We report minus the cosine coefficient and the sine coefficient, divided by the intercept, as $A,B$. In Fig. 4d and supplementary Fig. S8 we mask three corners containing panel labels, axes or scale bars. Color inversion uses nearest RGB distance to each respective palette. The reconstructed product in MΩ uses the numerical factor 0.001 for nS times MΩ squared. The product regressed on Fig. 4d has slope 1.024 and intercept 0.205 MΩ. Mirroring the pair map in either coordinate reduces correlation from 0.984 to 0.360 or 0.196. The offset is appreciable. We treat the scale from the image as approximate.

For the common mask, the untrimmed product has $(A,B)=(0.117,-0.030)$, changing to $(0.071,-0.119)$ on trimming. A large quadrature and short field caution against interpreting the digitization as a new measurement. We test widths 0.10 and 0.20, and resample 3 × 3 tiles in the full field or 2 × 2 after trimming. Tile percentiles are descriptive. The calibration $0.14(0.85±0.22)=0.119±0.0308$ uses the distance derivative from ref. 1, treating the displacement amplitude as fixed. An independent extraction of the same published curve from the digitization in ref. 5 gives 0.1173.

<!-- PAGE -->

## 2. A separate calculation of local charge

**Orbital calibration.** In the deposited Bi-2212 Green functions (5) we use the third column of each gc1 file and fifth column of each gc3 file, counting from one. This follows the authors' notebook including the oxygen coordinate rotation. With $I=-2\int_{-20}^{0}\mathrm{Im}\,G(\omega)d\omega/\pi$, we compute $I_{Cu}+2(1.38)I_O$. The factor 1.38 corrects the oxygen projection volume in that analysis. Composite Simpson integration on the nonuniform mesh gives changes of 0.007805 and 0.011075 electrons for Cu and the scaled oxygen pair. The total is 0.018880 per plane. Trapezoids give 0.018763. Omitting the projection correction gives 0.015831. Alternative orbital columns are diagnostic only and are not interchangeable.

The structures have apical distances 2.29969, 2.37479, 2.44989 and 2.52498 Å. We multiply the linear occupation slope by −0.14 Å for a homogeneous target $D_0=-0.0120266$. The displacement partly extrapolates outside the structural range. These input structures belong to one calculated series with effective self-doping. Assigning its response to a reference near 0.17 is a modeling assumption. The charge calculation in section 8 also allows the filling to change within each spectrum.

**Local measurement in the calculation.** For each position we evaluate the Nambu occupation before any tip kernel. An additional computation sums all thermally weighted electron-addition poles with the physical coherent residue, without a tunneling form factor. In the projected approximation $Z_i=2p_i/(1+p_i)$, so per spin

$$W_{add,i}=Z_i(1+p_i)/2=p_i,\qquad W_{occ,i}=Z_i(1-p_i)/2+(1-Z_i)(1-p_i)/2.$$

The second term of $W_{occ,i}$ is incoherent occupied spectral weight. On the 10- and 19-site solutions the addition sum and charge agree to within $4\times10^{-8}$ holes per Cu. These are two implementations of one sum rule. They share the Hamiltonian and are independent of the Josephson numerator and its normalization. The agreement checks the density implementation, without providing independent evidence that the projection is exact.

**Bias asymmetry.** The five digitized markers on either side of zero at absolute biases 0.10–0.30 V are equally spaced. In the PDF the occupied markers move up by 4.73–6.80 points and the empty markers down by 0.58–1.67 points. The ordering does not rely on the base of the logarithm. Fig. 3c is already Fourier filtered. We use the printed π ticks to locate phase and check 7.0 and 7.1 cycles. The respective broad-window harmonics are 0.0650 and 0.0680. The 20 pS occupied and empty edge harmonics are +0.179 and −0.00155 V at seven cycles. We require three consecutive samples beyond threshold. The palette ends at 32 pS, precluding the 40 and 80 pS checks.

<!-- PAGE -->

## 3. Effective Hamiltonian and solution

**Uniform sector.** We adopt a spin-symmetric bilayer with equal real order in both planes and no explicit stripe or spin order. For each bonding sector we take the hopping function

$$e_\pm=-2t(c_x+c_y)-4t'c_xc_y-2t''(C_x+C_y)\pm[u+4u'c_xc_y+2u''(C_x+C_y)],$$

where $c_i=\cos k_i$ and $C_i=\cos 2k_i$. The bilayer table in ref. 4 at 2.449 Å gives $t=0.440$ eV and ratios $(-0.238,0.153,0.093,-0.045,0.015)$ for the remaining five terms. A common on-site energy is absorbed in the chemical potential. We convert each of the four parameter rows to eV before fitting an individual linear slope times 0.14 Å, including the on-site energy. The resulting hopping drive is $e'_\pm$, with scalar on-site drive $v_0$ separated.

Let $h=(c_x+c_y)/2$, $f=(c_x-c_y)/2$ and $\alpha=3J_m/[2(1+p)^2]$. Our specific closure, inspired by ref. 6, is

$$H=\xi\tau_3+\Delta f\tau_1,\quad \xi=Ze_\pm-4\alpha\chi h-\mu,\quad E^2=\xi^2+\Delta^2 f^2,$$

$$p=\langle\xi/E\rangle,\quad \chi=-\langle h\xi/E\rangle,\quad 1=4\alpha\langle f^2/E\rangle.$$

Averages give each band equal weight. These are the zero-temperature equations for the nonzero pairing branch. We solve them by damped Newton iteration on midpoint meshes with a quarter-step offset of the second axis to avoid exact nodal crossings. $J_m$ is an effective coupling after renormalization. It is distinct from the bare magnetic exchange inferred from spin probes.

**Spatial continuation.** For any real field $a$ and hopping operator $b$, write $S(a,b)=(ab+ba)/2$. With $x_i=-\cos(Qr_i)$, the spatial Hamiltonian has diagonal block

$$S(Z,e)+S(Zx,e')-4S(\alpha\chi,h)+(v_0+s)x-\mu$$

and anomalous block $S(\Delta,f)$. We set $\alpha_i=3J_m(1+jx_i)/[2(1+p_i)^2]$. This endpoint symmetrization is a modeling choice. We vary the induced charge independently of the drive in the control runs. The baseline fixes only the spatial mean of $p_i$. The main model imposes the independently computed profile by fitting one potential per inequivalent site. We fold momenta along $Q$, diagonalize both sectors at each reduced momentum, and form $K=\tanh[H/(2k_BT)]$ with $T=2.1$ K. The local equations use the site diagonals of $K_{11}$, $-S(h,K_{11})$ and $4\alpha_i S(f,K_{12})$ respectively for $p_i,\chi_i,\Delta_i$. Inverse Broyden iteration enforces these equations with absolute residual below $3\times10^{-8}$ in holes, bond units or eV. This demonstrates stationarity of a selected solution branch, without comparing all possible ordered states.

<!-- PAGE -->

## 4. One-scale tip model and common gap calibration

Let $S_Z$ multiply each site by $\sqrt{Z_i}$. For an operator $X$ define the spatial filter $L(X)=(1-\eta)X+\eta fXf$. It interpolates between direct and neighbor-filtered tunneling (8). Define matrix functions $U=K/(\sqrt{H^2}+t_T)$ and $B=\gamma/(\pi((V-H)^2+\gamma^2))$ by spectral calculus. Take local diagonals of the two operators below.

$$J_T=S(f,L(S_Z U_{12} S_Z))/2,\qquad G=L(S_Z B_{11} S_Z),\qquad P=(J_T/G)^2.$$

The square and ratio act on the resulting site values. $t_T=35$ meV, $V=350$ meV and $\gamma=50$ meV. This anomalous kernel approximates a tip with one excitation scale. It assumes position-independent phase diffusion and a common barrier transmission in both channels. In a separate linear calculation we integrate a flat-band d-wave BCS tip. The kernel replaces $1/(E+t_T)$ by an angular average of $\int_0^\infty t_T c^2/(E+t_T c\cosh u)\,du$, $c=\cos 2\theta$ for $0≤\theta≤\pi/4$. For conductance we differentiate the zero-temperature current convolution with the corresponding tip density of states. At the initial field calibration this gives +0.108, +0.111 and +0.192 at 0.12, 0.17 and 0.21, respectively, with the filter held fixed.

**Calibration sequence.** A preliminary fit to the gap field itself gives $J_m=70.3$ meV and $j=-0.0833$. This misses the phase dependence of the observed spectral peaks. In the spectral fit we compute the local electron spectrum explicitly from folded eigenvectors, deposit pole strengths linearly on a 0.05 meV grid, and convolve with an 8 meV Lorentzian. We locate the strongest local maximum on each side between 0.45 and 1.5 times the uniform gap magnitude, with quadratic refinement. Half the separation is the normal-tip gap estimate. We also archive the result with 4 meV broadening.

We solve for $s$ by matching the uniform density susceptibility to $D_0$ at 0.17. We adjust $J_m$ and $j$ to match the mean of the three reported mean gaps (55, 47, 37 meV at 0.13, 0.15, 0.17) and the average signed spectral harmonic −0.045 (2). Finally $\eta$ matches +0.119 at 0.17. Training on a 100 × 100 mesh with ten sites yields $J_m=68.64$ meV, $j=-0.2239$, $s=-20.11$ meV and $\eta=0.6980$. The estimated gaps are 52.49, 46.16 and 40.33 meV. The large exchange-channel modulation is phenomenological. The charge target comes from homogeneous calculations and the structural offset absorbs missing physics. The main model takes $J_m$ and $j$ from this fit. The filter $\eta$ belongs only to this simpler model.

<!-- PAGE -->

## 5. Diagnostics for the one-scale tip model

**Held parameters.** We carry parameters unchanged to a 160 × 160 grid at $q=1/10$ and 152 × 152 and 228 × 228 grids at $q=2/19$. The two 19-site grids differ by less than 0.0005 in $A$. At $q=1/10$ the computed fractional spectral harmonics at 0.12 and 0.21 are −0.091 and −0.069. These overshoot the observed typical magnitude of 0.045. To test this failure, we use the same $J_m$ and $s$, adjust $j$ by a bracketed root search at each doping to enforce −0.045, and recalibrate one common filter at 0.17. This requires $j$ between −0.247 and −0.152 on the finer grid. The resulting endpoint $A$ values are +0.108 and +0.183. The fitted $j(p)$ is an alternative closure, without microscopic attribution.

**Interventions.** In the uniform-charge control we keep $x$ in hopping and exchange and solve for one potential per inequivalent site that enforces $p_i=p$. In the replay control we set the lattice drive to zero, impose the full solution's $p_i$, and determine the compensating potentials. We solve the bond and gap equations anew in both cases. At $q=2/19$, $A$ is +0.096 and +0.171 with uniform density, +0.037 and +0.043 on replay. The proxy from homogeneous solutions on a common scale decreases from 3.89 to 2.67 in model units. This scale is independent of the within-field normalization.

![](results/spectral.png){width=6.1in}

**Fig. S1. Two distinctions between observables.** The gap in the Hamiltonian and the separation of the tunneling peaks have different spatial responses. The shaded band represents the reported 9 ± 2% peak-to-peak range divided by two. The broad bias window conceals mismatches in the two subwindows.

**A spectral check.** We add the incoherent weight $R=(1-p)(1-Z)/2$ to the occupied spectrum only. Its trial density at binding energy $u$ is $R u^2\exp(-u/\theta)/(2\theta^3)$, with $3\theta=1.195$ eV, the reported mean threshold separation. We let this scale fall by 0.179 eV per unit $x$ from the occupied-edge fit to Fig. 3c. These are assumptions about a continuum, with no claim of a unique spectral reconstruction. The predicted 0.10–0.30 V ratio is 1.310 versus 1.334 digitized. A first-order inversion gives $D=-0.0127$ for the full window but −0.0359 and +0.0031 separately. Thus the normal spectra do not reliably validate $D$. The later two-electrode model includes the occupied sideband in conductance.

<!-- PAGE -->

## 6. Bounds for the one-scale linear response

**Response matrices.** Linearization couples local charge, bond expectation and gap. For the two uniform Nambu matrices at $k±Q/2$, let $E_a,E_b$ be the positive energies and $h_a,h_b$ the Hamiltonians divided by them. For perturbation $V$, put $W=h_aVh_b$. At zero temperature the first variation of the matrix sign is $(V-W)/(E_a+E_b)$. In the tip kernel the corresponding variation is

$$\frac{t_T(V-W)/(E_a+E_b)-W}{(E_a+t_T)(E_b+t_T)}.$$

These follow by adding the divided differences in the equal- and opposite-sign eigenspaces. For the normal response we use $\delta G=G_aVG_b$ before projection, including the external quasiparticle residues. We solve the resulting three simultaneous linear equations. A 5% displacement test on a 60 × 60 mesh at both endpoints and the reference gives per-unit amplitude discrepancies under 0.00005 against the finite solver.

**Parameter ranges.** We take the Cartesian product of three values each for $J_m$ (67, 70.3, 74 meV), $q$ (0.092, 0.102, 0.110), a feedback potential $-C\delta p$ with $C$ (0, 0.5, 1.5 eV), $\gamma$ (25, 50, 100 meV), and $t_T$ (20, 35, 60 meV). This gives 243 discrete blocks on each of two meshes, 128 and 256. There is no interpolation guarantee between these blocks. Within a block we vary $D_0$ continuously from −0.016 to −0.008, the magnitude of the entire tabulated structural drive from 0.5 to 1.5 times nominal and $j$ from −0.30 to −0.05. A separate test replaces the last interval by a mean gap-field response from −0.055 to −0.035. We vary $\eta$ continuously from 0 to 1. These ranges are stress tests, not confidence regions.

**Reduction.** At fixed filter the responses are affine in the three drive coordinates after eliminating the potential offset. Each corner response is the sum of two ratios of affine functions of $\eta$ with positive denominators. We split its unit interval into 128 pieces and bound each ratio by its values at the two ends. For each piece and endpoint we select $m$ from 0 to 4 in steps of 1/40. A common lower bound on $A_{end}-m(A_{ref}-0.0882)$ at all eight corners applies throughout their convex hull. If $A_{ref}≥0.0882$ this also bounds $A_{end}$ from below.

The independent checker treats each saved floating-point coefficient as a dyadic rational and rounds each ratio outward on a grid of $10^{-10}$. The worst lower bounds across both meshes and both families exceed 0.0310 and 0.1084. These statements concern the stored response functions. They do not cover uncertainty in quadrature, the underlying closure and finite-amplitude remainders. Lean checks the algebra of the filter bound and convex transfer, without certifying the eigenvalue computations.

<!-- PAGE -->

## 7. Countermodels and exact spectral test

**A competing bilayer.** We first ran an unprojected bilayer with a prescribed Gaussian d-wave gap and inferred the separable interaction at each concentration. We imposed a charge amplitude of −0.01177 from the rounded end-to-end occupation difference (4). With constant normal reference, the uniform response at 0.21 is positive but the finite-$Q$ response at $q=0.105$ is negative. At 0.17 the latter gives −0.065. It fails the reference sign. Even driving the full hopping table leaves a negative reference at this wavelength. Using $q=0.15$ per component instead produces a positive reference and opposite endpoint signs. The Bragg-vector measurement is consequential. These simulations are archived separately from the projected results.

![](results/response.png){width=6.15in}

**Fig. S2. Alternative models.** Left, unprojected response to a fixed charge wave. Squares show the folded calculations. Right, exact examples agreeing at the reference and for all uniform densities. The boundary case has zero contrast at 0.12.

**Why physical constraints matter.** Define

$$P_k=\exp\{[-(p+Dx-0.15)^2/2+k(p-0.17)Dx]/w^2\}.$$

At $D=0$ or $p=0.17$ all values of $k$ agree. A three-site stencil recovers $p$ from a sinusoid using $(p_{i-1}+p_{i+1}-2c p_i)/[2(1-c)]$, where $c=\cos(2\pi q)$. Pairing $x$ with $-x$ in the cosine projection gives the sign of $D[0.15-p+k(p-0.17)]$ exactly. The local model $k=0$ reverses. The three-site model $k=1$ does not. Lean checks the paired-moment inequality including an explicit margin for additive log errors. This is an identifiability result, not a selection criterion for Bi-2212.

**Fixed orbital mixtures.** Write the occupied and empty integrals of structure $i$ as $a_i$ and $b_i$, each linear in the two nonnegative weights. The sign of the fitted slope is the sign of $\sum_i (d_i-\bar d)a_i\prod_{j\ne i} b_j$, with $d_i$ the apical distances. The five monomial coefficients are strictly negative for both 0.10–0.30 and 0.10–0.20 V. Exact rational integration of the deposited decimals uses piecewise-linear interpolation and also a 50 mV sampling grid. The endpoint difference gives the same signs. The 0.20–0.30 V coefficients have mixed signs. The conclusion assumes fixed energy alignment. For example, 100 meV Gaussian broadening with a −50 meV energy offset changes the combined broad-window slope to positive.

<!-- PAGE -->

## 8. Charge inferred from the full orbital spectra

The input to the main calculation is the solution of a normal charge model. We count the Cu orbital and two planar oxygen orbitals per plane. We assume five electrons in this projected space at zero hole doping, a rigid displacement of the filling level within each spectrum and the oxygen projection factor in section 2. With spin included, let $N_i(u)$ be the sum of the integrated Cu and O weights at distance $d_i=2.44+0.14x_i$ and energy $u$. We anchor the occupation at zero by Simpson integration and integrate the linearly interpolated spectral density from zero to $u$. We interpolate in distance between adjacent structures and continue the last interval linearly above 2.525 Å. We solve

$$ z_i=N_i(\mu-(Kz)_i)-(5-p),\qquad \sum_i z_i=0,\qquad p_i=p-z_i . $$

The change $z_i$ counts electrons. The local Cu and O contributions to $p_i-p$ are minus their respective deviations from the spatial mean. The diagonal Fourier representation of $K$ is $1/\chi_b(k)-1/\chi_b(0)$. This is the extra cost of an inhomogeneous density in the unpaired bilayer relative to its uniform inverse compressibility. It can have either sign. For $g(e)=\tanh[(\mu_b-e)/(2w)]$ we use

$$ \chi_b(k)=\left\langle\frac{g(e_b(l))-g(e_b(l+k))}{e_b(l+k)-e_b(l)}\right\rangle . $$

We average the unprojected dispersion of section 3 over both bands and a 320 × 320 mesh, taking the derivative limit and fixing $\langle g\rangle=-p$. We set the energy smoothing $w=10$ meV and test 5 and 20 meV. It is separate from the microscope temperature. The largest change in $D$ upon doubling the mesh is below $5\times10^{-7}$. Positive curvature of $\mathrm{diag}(1/N_i')+K$ checks local stability. In the nominal series $\mu$ runs from +169 to −44 meV. A local calibration fixes only the changes in orbital filling. Its use as an absolute electron count is an assumption.

**Uniform sign bound.** For the ten-site problem, take any fixed linear $K$ with Euclidean operator norm at most 0.50 eV. The nominal matrices meet this condition numerically at all six dopings. For $0.12\le p\le0.21$ and norm of $z$ at most 0.06, one can choose a unique $\mu$ in [−0.10, 0.21] eV. Even allowing a 0.03 eV site displacement, the bounding means at −0.07 and +0.18 eV are 4.78102 and 4.88448 electrons. The site derivatives lie between 0.30 and 0.51 per eV over [−0.13, 0.24].

<!-- PAGE -->

## 9. Why the charge sign is fixed in this model

Let $Tz$ be the updated electron vector on the right of the charge equation with the mean enforced. For two arguments, write $a$ for the change in the output and $v$ for minus $K$ times the change in input. The slope bound implies

$$ a_i^2\le0.51 a_i(\delta\mu+v_i),\qquad
   \sum_i a_i=0,\qquad \|a\|_2\le0.51\|v\|_2. $$

Summation cancels the unknown chemical potential change. Cauchy–Schwarz gives the norm bound. The map is a contraction of factor 0.255. For $H(z)=x\cdot z/5$ the rational calculation gives

$$ H(T0)>0.0066,\qquad \|T0\|_2 < 0.036,\qquad
    \|T0\|_2\le 1.03\sqrt 5\,H(T0). $$

Consequently $T$ sends the ball into itself. Its unique fixed point there satisfies $\|z-T0\|_2\le 0.255\|T0\|_2/(1-0.255)$. Since the projection has norm $1/\sqrt 5$, the electron harmonic changes by at most 35.6% of its initial value. The hole harmonic therefore satisfies **$D<-0.0042$ throughout the interval** under the stated assumptions. No pairing or tunneling parameters occur in the argument.

**Numerical certificate.** The independent checker integrates the decimal files as rationals, enclosing each Simpson panel on a grid of $10^{-22}$. It brackets $\pi$ by Machin's identity with alternating remainders, and $\sqrt 5$ by squaring rational endpoints. The occupations on every spectral subinterval are quadratic. On an interval $[a,b]$ their three Bernstein controls are the values at $a$ and $b$ together with $N(a)+(b-a)N'(a)/2$. The 192 vector controls cover 64 subintervals. A linear lower bound, a norm ball and a cone bounded by a positive multiple of a linear functional are all convex. Checking the controls suffices. Derivative bounds use the two endpoints of each affine piece.

Charge.lean verifies the scalar bracketing, contraction estimate and fixed-point sign implication. The arithmetic enclosure of the spectra is performed separately in orbital_bound.py. Neither calculation bounds a change in the assumed projection or an arbitrary doping dependence of the spectral functions.

For a check on the filling convention we replace the target by the mean zero-energy occupation plus $0.17-p$. Then $D$ is −0.00921 and −0.01747 at the endpoints. Omitting the oxygen correction with this relative anchor gives −0.00736 and −0.01531. Clipping structural distances to the data gives −0.00664 and −0.01247. The corresponding recalculated $A$ values span 0.141–0.147 and 0.183–0.196.

<!-- PAGE -->

## 10. A nonlinear check on the kinetic energy of charge redistribution

We compare the quadratic correction of section 8 to a second functional. This calculation shares the same local orbital equation of state. It evaluates motion in the spatially varying band directly, including the mixed response to hopping and density. Write $m_i=1-p_i$, $n_i=4+m_i$, and use the Legendre transform of the electronic grand potential at fixed site occupations. Let $F_b$ denote that transform for a periodic unpaired band, and $f_b$ the homogeneous free energy per site. Take

$$ \mathcal{F}=\sum_i f_{\mathrm{orb}}(n_i,d_i)
       +\lambda\left[F_b(\{m_i,d_i\})-\sum_i f_b(m_i,d_i)\right]. $$

Here the derivative of $f_{\mathrm{orb}}$ with respect to density is the inverse function of $N_i$. The subtraction preserves the homogeneous equation of state. At uniform distance and density the Hessian of the bracket is the difference of inverse susceptibilities in section 8. The primary nonlinear check uses $\lambda=1$. The energy functional is an ansatz. We do not infer the interacting kinetic energy from a bare band alone.

**Stationarity.** Write $u_i=N_i^{-1}(n_i)$ and $u_{b,i}$ for the homogeneous bare chemical potential at $m_i,d_i$. Diagonalize the unpaired cell with site potentials $u_{b,i}+(\mu-u_i)/\lambda$ subtracted. Adjust $u_i$ and $\mu$ until its densities equal $m_i$ and the mean constraint holds. We use adjacent hopping rows, symmetrize each bond as in section 3 and evaluate the density Jacobian by divided differences of the Fermi function. A scalar on-site shift cancels between the two bare terms to below $10^{-11}$ in $D$. All residuals are below $1.1\times10^{-11}$ and calculated minimum curvatures exceed 1.25 eV. The 160 and 320 meshes differ by less than 0.00003 holes in $D$.

![](results/charge_transfer.png){width=5.7in}

**Fig. S3. Nonlinear and uncorrected charge calculations.** The bare band control uses the tabulated hopping with and without the on-site shifts, omitting the local orbital calibration. Normalization, interaction and superconducting solver are unchanged across curves. The maximum difference in $D$ between the primary and nonlinear profiles is 0.00062. Their pair harmonics differ by at most 0.00089.

<!-- PAGE -->

## 11. Charge interventions and the local uniform approximation

To impose a charge vector we solve for site potentials together with the bond expectations and pairing fields. The equation for the density on each site is replaced by its difference from the target. A constant change of all potentials can be absorbed into the chemical potential. This eliminates the one-scale offset $s$ of section 4. The electron-addition sum is evaluated only after convergence. It agrees with the imposed profile within $4\times10^{-8}$ holes. Independent characterization here means that the imposed vector comes from the Cu and O spectra, without fitting to the Josephson images. The addition sum is a consistency check.

We solve separately for each uniform doping from 0.095 to 0.235 in steps of 0.001 on meshes of 200 and 320, with the same tip, interaction, spectral parameters and units as in the nonuniform calculation. We never divide these means by a mean for each field. We interpolate the uniform $F$ to every $p_i$ before projecting on $x$. The first-order check uses the slope of $\ln F$ at offsets ±0.003, with ±0.001 and ±0.005 also archived. A finite-wavelength charge replay does not have to equal the result of local substitution. The underdoped results differ even in sign.

![](results/charge_control.png){width=6.1in}

**Fig. S4. Independent calibrations.** The calculated uniform pair proxy peaks near 0.138 in the main contact model. The data in the right panel are oxygen interstitial densities extracted from Fig. 3 of ref. 3. Transition temperatures index the four profiles. We do not use transition temperature to assign doping.

**Defects.** We invert the vector bar coordinates in ref. 3, rotate the reported crest to phase zero and use 20 phase bins. The SrO interstitial contribution is −0.0157 to −0.0284 defects per Cu in the fundamental using 0.38 nm per Cu. As a stress test we add one hole per interstitial and subtract one per vacancy, remove the mean and retain harmonics $l=1$ through 4. We attenuate each by $\exp(-2\pi l\,0.30/2.6)$ with distances in nm. The 91 K profile has no vacancy series and we omit that term. We apply each template at each endpoint, allow complex Fourier coefficients and solve the charge-constrained problem anew. The predicted $A$ ranges are 0.160–0.172 and 0.211–0.220. This test is conditional on the assigned defect charges and screening. It does not equate a defect count to a measurement of mobile holes.

<!-- PAGE -->

## 12. Two superconducting electrodes

**Contact.** The sample is the constrained solution of section 3. The tip is a uniform tetragonal bilayer on a 320 × 320 mesh. The weak tunneling matrix couples the local form factor 1 on each side with amplitude $\alpha_T$ and the neighboring $d$ form factor $f$ on each side with amplitude $\beta_T$. We assume real amplitudes, aligned axes and a fixed orientation. Under interchange of the in-plane axes the normal cross term of a tetragonal tip is odd. The diagonal anomalous terms are also odd. The normal current has two diagonal contributions and the pair current has one cross contribution. We enforce this symmetry analytically. The relative normal intensity is $u=\beta_T^2/(\alpha_T^2+\beta_T^2)$.

**Anomalous contraction.** For each signed sample pole of energy $\epsilon$, let $a_m,b_m$ be the particle and hole components, multiplied in site space by $\sqrt Z$, then projected through $f^m$ at the contact. The signed weight at positive energy $E_s=\mathrm{abs}(\epsilon)$ is

$$ w_s=\mathrm{sgn}(\epsilon)\,\mathrm{Re}(a_0\overline{b_1}+a_1\overline{b_0})/2 . $$

At a uniform tip the corresponding sum over the two poles is proportional to $\Delta_t f^2/E_t$. We absorb the uniform tip residue and other common factors in the choice of units. With retained fractions $s_s,s_t$ the virtual pair amplitude at a sample site is

$$ J_i=\sum_{a,b}\frac{w_{s,ia}s_s(E_{s,a})w_{t,b}s_t(E_{t,b})}{E_{s,a}+E_{t,b}}. $$

For a constant contact the factor $\alpha_T\beta_T$ is common to the entire map. For a spatially varying contact we restore it explicitly in section 16.

**Normal current.** At positive bias $V$, in electron volts with $e$ absorbed, we evaluate

$$ I_m(V)=\int_0^V\rho_{s,m}(V-y)\rho_{t,m}(-y)\,dy,\qquad I=(1-u)I_0+uI_1. $$

We interchange the occupied and empty sides for negative bias. Differentiation includes the boundary term $\rho_{s,m}(0)\rho_{t,m}(-V)$ and the convolution with the derivative of the sample spectrum. We compare direct integration and FFT convolution. The electron projection uses the squared modulus of $a_m$. All normal and anomalous sums include both bilayer sectors. Linear deposition onto a 0.5 meV energy mesh for fitting and 0.25 meV for prediction preserves the spectral weight. Anomalous poles within one bin of zero use the first positive bin. The initial calculation uses zero-temperature tunneling after the finite-temperature sample solve. Section 17 tests this approximation.

<!-- PAGE -->

## 13. Spectral redistribution, setpoint and calibration

For a pole at energy magnitude $E$ let $l(E)=1/[1+(E/c)^6]$. Of its normal weight, $l$ has width $\gamma$ and $(1-r)(1-l)$ has width 70 meV. The remaining $r(1-l)$ is moved into a continuum on the same half-axis. We retain $s(E)=1-r(1-l)$ in the anomalous channel. The normalized continuum at $y\ge0$ is proportional to

$$ (1-\exp(-y/o))^2\exp(-y/d). $$

The onset $o$, decay $d$ and transfer fraction $r$ can differ between tip and sample. The occupied spectrum also includes the sideband in section 5, with no spatial energy shift on the uniform tip. For the normal spectrum we use half-axis Lorentzians centered at $E$, reflected at zero. A fraction $z$ uses the difference of the positive and reflected Lorentzians divided by $(2/\pi)\arctan(E/\gamma)$, which vanishes at zero bias. The remaining fraction uses the sum. Both have unit area on the half-axis. The zero-pole limit is implemented explicitly. These are phenomenological line shapes.

**Feedback.** Let $G_i=I_i'(0.35)$ and $a_i=0.1/I_i(0.015)$ in units giving current in nA and conductance in nS. Then $R_i=1000/(a_i G_i)$ in MΩ. For spatially uniform phase diffusion, $g_{0,i}$ scales as $(a_iJ_i)^2$. Thus the normalized signal is proportional to $(J_i/G_i)^2$. This cancellation assumes identical scalar transmission in the two channels. The height setting still constrains the absolute conductance.

Ref. 1 uses 350 pA at +350 mV for the second gain range. A purely multiplicative gain in this range cancels in the overlap calibration. In the main calculation we apply the first range gain to the entire calculated spectrum. This corresponds to identical parabolic fitting windows in the two ranges. As a check we fit each site to a constant plus a quadratic over absolute voltages from 1 to 15 mV for the first range and to 20, 25, 30 or 35 mV for the second. We multiply the second curve minus its fitted intercept by the ratio of curvatures and restore the first intercept. Across all five choices the endpoint $A$ values span 0.112–0.144 and 0.188–0.237. The reference resistance spans 18.14–19.74 MΩ. Real instrumental backgrounds, smoothing and offsets are not determined by this calculation.

<!-- PAGE -->

## 14. Calibration data, fit selection and stress tests

**Spectrum.** The black trace in Fig. S6c of ref. 1 is a representative example. We compare it to the phase average as a modeling choice. We extracted 487 positions from the original embedded image between −313 and +313 mV, excluding absolute voltage below 18 mV. We do not extrapolate the trace to 350 mV. Fig. S8 supplies the separate resistance constraint. The nominal mean of the inverse resistances gives 60.45 nS. The reciprocal of the mean resistance gives 55.15 nS. We fit the mean resistance.

**Training.** We withhold absolute biases of 100–150 mV and 260 mV and above from the residual used for selection. This is an exploratory diagnostic on an inspected figure. For each subset let $e$ be the Euclidean norm of residuals divided by the norm of the data. The main loss is

$$ e_{\mathrm{train}}^2 + 25(A_{17}-0.119)^2 + (\overline{R}_{17}/18.1328-1)^2 . $$

The weights are modeling choices. We require positive mean spectral predictions on the sampled voltages and positive site conductance at +350 mV. The grid comprises tip concentrations 0.13, 0.17, 0.21 and 0.25, cutoffs 55 and 80 meV and widths 2, 4 and 8 meV. In each block we search $0.05\le r\le1$, $15\le o\le150$ meV, $80\le d\le800$ meV, $0.01\le u\le0.99$ and $0\le z\le1$ by differential evolution and coordinate refinement. We choose by loss at 0.17 on the baseline self-consistent density, then freeze the parameters and apply the independent orbital density. The baseline endpoints are +0.148 and +0.183.

**Selected values.** The main fit uses a 0.13 tip, $c=55$, $\gamma=4$ meV, $r_s=0.291$, $r_t=0.748$, $(o_s,d_s)=(35,116)$ and $(o_t,d_t)=(129,226)$ meV. Both $u=0.01$ and $z=1$ are boundary values. With orbital density the full trace error is 23.5%. Without the pair term in the loss, the resistance and spectrum alone yield +0.358 at the reference on the training grid. The reversing solution in Fig. 2 is a separate fit using $z=0$, a free positive scale and no resistance term. At 0.17 its spectral shape error is 20.8% before feedback and 39.3% with the actual setpoint and orbital profile. This comparison rejects one reversing solution. It cannot rule out all contacts.

<!-- PAGE -->

## 15. A continuous test of the calibrated contact

**Five independent variables.** Hold the selected onset energies, decay energies, widths and cutoff fixed. Use either a 0.13 or a 0.17 tip. The two transfer fractions range independently over [0.05, 1]. The two nodal fractions independently span [0, 1] and $u$ spans [0.01, 0.99]. The same values apply across doping and all sites. At each doping and site, $J$, $G$ and the setpoint current $I$ are affine in each variable separately. This follows by multiplying the two electrodes' spectra and adding the two normal intensities. The anomalous sum is independent of $u$ after removal of a common factor.

Thirty-two vertex maps per tip and grid therefore suffice. Interpolation within any subbox gives convex weights common to all sites and dopings. A midpoint split replaces one face by pairwise averages. At any trial point it suffices to follow the child containing that point.

**Resistance exclusion.** In each subbox, find the smallest ratio $I_i/G_i$ among its vertices with positive $G_i$. The implied inequality $I_i\ge r_iG_i$ also holds at vertices with nonpositive denominators since $I_i>0$. It holds throughout the box. If a site cannot have positive conductance, exclude that box. Otherwise reject it if $1000\sum_i r_i>28.25$ at the reference. The factor 1000 includes the ten-site average. The ceiling is a deliberately permissive mean close to the 95th percentile of the published pixels. It is a sensitivity criterion, not a sampling interval.

**Harmonic bound.** Divide $J_i$ and $G_i$ by their respective sums over sites. This leaves $A$ invariant. When all entries are positive, each normalized quantity lies between the smallest and largest corner ratios. Bound their squared ratio at each site by $[l_i,h_i]$. If $\sum_i (2x_i-t)y_i>0$ using $y_i=l_i$ for positive coefficients and $h_i$ otherwise, then $A>t$. Reversing the choices gives the upper test used to exclude references below 0.0882. We bisect all unresolved boxes.

The four resistance-only trees require 1,105 terminal boxes combined. The four adding the reference lower bound use 1,929. Independent integer replay treats each stored vertex as a dyadic rational, encloses the exact structural coordinates and rounds ratios outward in steps of $10^{-13}$. Box.lean checks the algebraic reductions. The certificate pertains to the saved multiaffine interpolants. It omits the error of generating their vertices and uncertainty in the fixed spectral shapes, which were calibrated using the reference.

<!-- PAGE -->

## 16. Can different tunneling paths change the result?

For a site-dependent squared amplitude ratio $q_i=(\beta_{T,i}/\alpha_{T,i})^2$, restore the factor that canceled in section 12. For channel conductances $G_0,G_1$ before mixing,

$$ P_i\ \propto\ q_i J_i^2/(G_{0,i}+q_iG_{1,i})^2. $$

At $q_0=1/99$ we recover the main calculation. Varying the amplitude ratio by $\exp(bx_i)$ first gives zero contrast at $b=-0.07190$ and $-0.09481$ at the endpoints. These correspond to ratios between opposite extrema of 1.155 and 1.209. Setting $b=2(p-0.17)$ keeps every reference prediction fixed and reverses the endpoint comparison. The mean resistance at each concentration changes by less than 0.001 MΩ. Hence a resistance constraint cannot on its own guarantee a constant contact.

**A microscopic bound.** A vertical path through Bi and apical oxygen is motivated by ref. 9. We take levels $+B$ and $-A_o$ with $B=1.800±0.180$ and $A_o=2.353±0.180$ eV. The centers use the Bi and SrO-layer O p on-site values of ref. 9 as detunings in a reduced model. We assume this energy alignment. The excursions are a sensitivity range. For real coupling $t$ the off-diagonal resolvent is $-t/D(e)$ with

$$ D(e)=A_o B+t^2+(B-A_o)e-e^2 . $$

We hold the filter Hamiltonian fixed while shifting the chemical potential by $\delta=\mu(p)-\mu(0.17)$ from section 8. Its magnitude is below 0.111 eV at each target. Then $d=D(\delta)/D(0)$ lies in [0.967, 1.033]. Moreover $B-A_o-\delta<0$, so every $d$ at the same doping lies on the same side of 1. A direct path has $d=1$. If the reference amplitude ratio is constant, its multiplier $r_i$ for any two such paths lies in $[0.967,1/0.967]$. With $g=G_{0,i}>0$ and $h=q_0 G_{1,i}>0$, the change factor is

$$ P'_i/P_i=\frac{r_i^2(g+h)^2}{(g+r_i^2 h)^2} . $$

Its inverse square root is a convex combination of $r_i$ and its reciprocal. Filter.lean verifies this argument. Rational evaluation of the worst independent site changes gives $A>0.05730$ and $A>0.10231$ on the two stored endpoint maps. This bound excludes changes in path coupling with doping, cancellations between resonant paths and frequency dependence.

<!-- PAGE -->

## 17. Frequency dependence and thermal broadening

**Dynamic filter.** We tested departures from the static reduction at fixed main-model parameters. Vary both site energies by independent slopes −0.18, 0, +0.18 eV times $x$. Set $t=t_0(1+b x)$ with $t_0=0.30,0.75,1.23$ eV and $b=-0.20,0,0.20$. A filter acts on the direct channel, on the neighbor channel or on both. In one normalization we divide the resolvent by its value at the same site at the reference Fermi energy. In the other we divide by its value at the reference and $x=0$. These alternatives give 486 models. They are variations of a two-orbital reduction, without a claim to reconstruct the full surface band structure.

Write the resulting frequency-dependent multipliers as $M_0,M_1$. In each normal channel multiply its sample spectrum by the squared multiplier at energy $E+\delta$ and differentiate the entire product. At imaginary frequency take the real part of $M_0(i\omega+\delta) M_1(-i\omega+\delta)$. Insert it under the integral in the identity

$$ \frac1{E_s+E_t}=\frac2\pi\int_0^\infty
       \frac{E_s E_t\,d\omega}{(E_s^2+\omega^2)(E_t^2+\omega^2)} . $$

After summing the two spectra separately at each integration node, only scalar products remain. We use Gauss–Legendre quadrature of order ten between dyadic boundaries from $2^{-16}$ to $2^{14}$ eV, including the first interval from zero. Removing both filters recovers the discrete spectral sum to relative error below $10^{-12}$. Repeating with order six changes the amplitude by less than $1.1\times10^{-9}$ relatively. Of 486 cases, 148 satisfy the reference contrast range 0.0882–0.1498 and resistance within 20% of the image mean. None of the 13 reversing cases passes both.

**Finite lifetime check.** In a separate run we broaden each retained anomalous residue with the same nodal half-axis kernel as the normal spectrum. For positive energies $a,b$, the thermal replacement for the sum denominator is

$$ [b\tanh(a/2k_BT)-a\tanh(b/2k_BT)]/(b^2-a^2). $$

We use its derivative limit for equal energies. The zero-temperature matrix depends on the sum of bin indices and is contracted by FFT after reversing one vector. Direct summation adds the thermal correction up to $43 k_BT$ on either axis. Doubling the integration cutoff from 3.6 to 7.2 eV changes $A$ by less than 0.000006. This check concerns the anomalous kernel. The normal current retains its zero-temperature approximation.

<!-- PAGE -->

## 18. Independent low-voltage checks and a matched tip

We decoded the four pairs of conductance maps in supplementary Fig. S7 of ref. 1 with their common 0–14.5 nS scale, excluded annotations and used the phase from Fig. 4b. The paired topographs of Fig. S6 correlate with the main one at 0.998 and 0.821. We repeat phase fits with each. The two images at 10.5 mV have very weak spatial agreement ($r=0.096$) and little structural contrast. These are derived images from the same experiment.

Averaging the two ranges gives 2.65, 4.06, 6.49 and 10.49 nS at 3.5, 7, 10.5 and 14 mV. A constant plus a quadratic through these points by least squares integrates to 78.0 pA between zero and 15 mV. This estimate omits structure between sampled biases and any electronic offset. It motivates a second scale test. It does not revise the stated setpoint of 100 pA.

![](results/low_check.png){width=6.1in}

**Fig. S5. Independent low-bias diagnostics.** Points show the two published gain ranges. The main fit uses the nominal setpoint. The matched-tip curves use the 78 pA sensitivity scale. Matching the reference Josephson amplitude can degrade the fit to the subgap spatial contrast.

The flake in ref. 1 was picked up from the reference surface. We therefore also set the tip doping equal to 0.17. We vary its effective interaction over 60, 68.64 and 77 meV, cutoff over 45, 55 and 70 meV and width over 2 and 4 meV. The two nodal fractions vary independently. We mix the uniform sample spectral width with a fraction $b$ of spectra at width $\gamma(1±0.6x)$, allowing either sign. We add the squared relative error of the four means, nine times the mean squared harmonic error and nine times the squared deviation of the resistance harmonic from −0.05164. We repeated the fits after a trial with near-zero minimum conductance became negative on grid refinement, imposing a 10 nS floor at the sampled spectrum points on the training grid.

With the pair constraint, the 78 and 100 pA cases give endpoints (0.159, 0.198) and (0.164, 0.201). Without that constraint the reference predictions are +0.349 and +0.361. No raw Josephson channel enters the latter objective. In a different test of the main fit, varying only the sample linewidth as $\gamma(1-0.588x)$ reproduces the resistance harmonic and gives $g_0$ contrast +0.228. Such a large linewidth variation is an assumption.

<!-- PAGE -->

## 19. Additional falsification tests

**Unrestricted shape search within section 13.** For each of 24 discrete blocks and each endpoint we searched the eight continuous parameters to minimize $A$ subject to positive conductances, reference contrast within 0.0308 of 0.119, mean resistance within 20% of the image mean and relative spectrum error at most 30%. Each search used 20 population members, 28 generations and coordinate refinement, initialized partly around the calibration fits. With orbital density, ten of the 48 searches returned feasible points on the 100 mesh. The smallest endpoint values among them were 0.0922 and 0.1520. On the 160 mesh the same ten remained positive but only two stayed within every tolerance. Several optima lie very near the imposed feasibility boundaries. An analogous search on the baseline density is archived. A finite optimizer does not provide a continuous bound on unknown spectral shapes.

**Other contact families.** We also stored spectra for constant lifetime, complete transfer and partial transfer with shared continuum shapes. In the last family a separate rational calculation clears the ten positive $G_i^2$ denominators. The harmonic inequality is then a polynomial of degree at most 18 in the mixing weight. We subdivide the admissible interval in Bernstein form, excluding references that miss the calibration. One example per grid admits a small negative overdoped value close to −0.004. All stored instances satisfy $A(0.21)>-0.01$ and $A(0.12)>0.05$ under the reference test. Imposing at most 45% spectral error also gives $A(0.21)>0.05$ in that restricted family. These bounds and the five-variable bound of section 15 concern different families.

**Transfer to break junctions.** Table I in the preprint of ref. 10 reports mean critical-current–resistance products of 4.1, 2.9 and 2.4 mV for underdoped, optimally doped and overdoped groups, across 18, 14 and 10 junctions. A break junction has two electrodes of the sample material. Its geometry and normal-resistance definition differ from the microscope. We deliberately transfer the main spectral parameters to two uniform electrodes at equal doping. We normalize the predicted product by its mean in the 30–40 meV gap bin, taking the average conductance at opposite biases as the normal denominator. We average uniformly over computed fillings in each reported gap interval.

At 200, 250, 300 and 350 mV the 44–57 meV group gives ratios 0.884, 0.843, 0.788 and 0.723 versus the reported 1.414. The 15–20 meV bin requires extrapolating our model to 0.278–0.308. We do not identify those fillings with the experimental samples. This unsuccessful transfer directly cautions against interpreting our computed $F$ as a universal function of doping.

<!-- PAGE -->

## 20. What the published figures constrain

![](results/evidence.png){width=6.0in}

**Fig. S6. Calibration data and the limitations of a charge proxy.** (A) Vertical displacements in PDF points of normal-tip spectral markers at the two structural extrema (1). Upward means greater conductance. (B) Changes of Cu and oxygen occupations integrated from the electronic structure archive (5). (C) Harmonic of the occupied-to-empty ratio for three energy windows. The filtered experimental line cut and the orbital spectra include different tunneling matrix elements and backgrounds. (D) Harmonics on the common image mask before and after trimming. The resistance and slope were separately digitized and multiplied pixel by pixel.

At 0.17 the primary two-electrode sample spectrum, viewed through a featureless normal tip, gives a broad-window asymmetry harmonic of +0.0749 and a mean ratio of 1.136. The corresponding line-cut estimates are +0.065 and 1.334. Holding the incoherent-band energy fixed changes the predicted harmonic to +0.0045 with precisely the same imposed charge. A phase-dependent high-energy spectrum can masquerade as a density signal in a restricted window.

In the +350 mV geometry only the empty sample and occupied tip enter the normal denominator. A change in the spatial dependence of the occupied sample sideband therefore leaves the main calculation unchanged. At −350 mV the sideband matters. Keeping its scale uniform gives $A=-0.783$ and $-0.697$ at the endpoints. In the main sideband model the corresponding values are −0.265 and −0.231. Normalizing by the geometric mean of both conductances instead gives −0.064 and −0.023. The numerator is identical in these comparisons. They make a bias-dependent prediction that is especially sensitive to the high-energy spectral model.

The cropped image has fewer than eight complete periods. The tile resampling in section 1 is an image diagnostic. We do not count these tiles or the separate bias maps as new experiments. We have no independent estimate of the error incurred by comparing a representative trace in Fig. S6 of ref. 1 to the spatial mean in the calculation.

<!-- PAGE -->

## 21. Virtual microscope

**Pilot and allocation.** We simulated a development pilot at 0.12, 0.17 and 0.21 in two blocks with one crystal of each type per block. Each crystal contributes two fields. The pilot uses a separate seed and contributes no observation to the main series. The main simulation uses 24 complete blocks of all six concentrations. Within each block the order is randomized and the simulated tip is shared. True doping jitter and assignment error have standard deviations 0.001 and 0.0015. Assignment error represents the uncertainty of a label. We did not simulate photoemission spectra.

**Maps.** We sample a 39 nm square with 160 × 160 pixels and 15 structural periods. A cosine interpolant transfers the ten-site charge, conductance and normalized signal to the phase of every pixel. Doping interpolation is piecewise linear with short extrapolations for jitter at the series boundaries. Topography contains the fundamental, second harmonic, a phase warp and white noise. We trim one period from every edge and simulate 2.5% random losses. The largest simulated loss in any phase bin is 4.33%. The transmission includes log-normal noise of log SD 0.08. The block and crystal perturbations of $A$ have SD 0.009 and 0.035. Noise in the addition-weight channel has SD 0.004 holes per Cu. These are chosen stress levels.

**Current extraction.** In units of 30 µV, a sweep contains 241 samples between −10 and +10. We fit $CV/(V^2+V_c^2)+bV+d$ on nine widths from 26 to 34 µV. We project the signal plus white noise onto an orthonormal basis of all templates and both backgrounds. The omitted orthogonal residual has identical squared norm for every candidate. We retain the signed coefficient of the best template. The estimate of $P$ is the slope $C/V_c^2$ times squared resistance. We repeat the fit with $C/(2V_c)$ and with reverse sweeps at 25% higher resistance. Overlap transfer uses noisy parabolic curvatures and an intercept correction. We run the same phase extraction on all models, without using the pair trace to find the carrier.

For the principal series the maximum absolute difference in $A$ from peak extraction is under 0.00070. The reverse and filter-width checks change it by less than 0.002. The displaced carrier gives absolute values below 0.032. We tabulate 16 phase bins per map and resample 25 contiguous tiles with 499 draws per field. Each nominal tile spans 2.6 periods. Spatial errors only describe within-field extraction. The simulator assumes a registered surface and cannot test hardware stability, damage, missing-phase mechanisms or sample preparation.

<!-- PAGE -->

## 22. Power, uncertainty and reproducibility

**Replication.** Removing group and block means from the six pilot values gives a residual SD of 0.03449 on two degrees of freedom. We therefore propagate considerable variance uncertainty. For each trial take the crystal SD as $s\sqrt{2/X}$, with $s$ the pilot residual SD and $X$ a chi-square variate on two degrees of freedom. This is a sensitivity distribution. The SD of the shared block perturbation stays 0.009. A second calculation fixes the crystal SD at 0.035. We assume failed complete blocks are repeated, with a 5% block failure rate and 10% independent crystal failure probability. These attrition assumptions affect recruitment cost only.

For each of seven block counts we simulate 40,000 series and ask whether marginal 97.5% two-sided Student intervals resolve both signs for effects −0.05 and +0.05. With pilot uncertainty the probability is 65.8% for 12 blocks and 79.5% for 20. The first tested allocation to exceed 80% is 24 with 82.7%. The full model gives 98.2% at 24. For the local approximation the probability of correctly resolving both signs is only 6.6%. Power is a property of the chosen noise model.

**Inference.** Fields are averaged equally within crystal. In the complete design the group mean averages one observation from each independent block. A multiplier of 2.398 on the standard error at 23 degrees of freedom gives marginal 97.5% intervals. Bonferroni coverage for both endpoints is at least 95% under the stated Student model. A separate paired contrast gives high minus low $0.0362$ with a nominal 95% interval 0.0157–0.0566. A separate uniform calibration simulator uses 24 blocks at $p±0.003$, shared log gain noise of SD 0.035, independent log errors of SD 0.01 and filling jitter of SD 0.0005. We resample main and calibration blocks independently 10,000 times, preserving joint charge and pair errors within each main block. Synthetic $A-D\,d\ln F/dp$ is 0.166 (0.148–0.185) and 0.127 (0.103–0.150) using marginal percentile intervals. These intervals do not include uncertainty in the physical theory.

**Reproduction.** The README describes source checksums, scripts and data dictionaries. Synthetic series 0 and 1 inject opposite and equal endpoint signs, series 2 uses the one-scale tip, series 3 the full model, series 4 charge replay, and series 5 local substitution. Synthetic and digitized observations are separate tables. The Lean files establish the indicated algebraic implications. There is no certified error bound from a microscopic interacting solid to the effective Hamiltonian, no exhaustive search over alternative ordered phases and no claim of a measured endpoint value.
