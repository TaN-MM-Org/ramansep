# Changelog

## 0.18.0 (2026-12-06)

The joint fit of two overlapping Voigt peaks, which the limits listed as
missing. Every earlier result is unchanged.

### Added

- `fit_two_modes(..., profile="voigt")`: Voigt peaks, each in its own
  window (`fit_voigt`), or with `joint=True` both together on a shared
  constant or linear baseline, with the analytic Faddeeva-function
  Jacobian, the damping rule and stopping tests of the joint Lorentzian
  fit, and its two covariance choices (`noise="constant"` or
  `"varying"`). `VoigtFit` gains `slope`, `slope_sigma` and
  `center_correlation` (defaults keep earlier results). On the
  noiseless pair of example 22 the centers come out exact, where the
  separate Voigt fits are off by 0.024 cm^-1 and a joint Lorentzian fit
  by 0.023 cm^-1.
- Example 22; 5 new tests (182 in all).

## 0.17.1 (2026-12-03)

Documentation only: no code, results or printed output changed.

### Changed

- The README is now a short overview: what the package does, how to
  install it, a first example and where to read on. The rest moved
  into `docs/`, with the same text apart from the wording changes
  below: `examples.md` and `tutorials.md` (the examples keep their
  numbers), `guide.md` (the words used, units and conventions),
  `reference.md` (every function), `checks.md` (how the results are
  checked, and the corrections of earlier versions) and `limits.md`
  (when the package refuses an input, and what it does not do). The
  "What changed" summaries left the README; the full notes stay in
  this file. `docs/` ships in the source distribution, and the tests
  that compare printed output with the documentation now read the
  README and `docs/` together.
- Plainer wording: the double hyphen used as a dash is replaced by a
  colon, a comma or parentheses, and units use American spelling.

## 0.17.0 (2026-11-25)

The smoothness weights of the map inversion can now be chosen from the
data, the map inversion takes correlated shift errors and is much
faster for maps with one error bar per mode, a calibration with a
fitted offset can be planned, decimal commas are read, and two fixes.

### Added

- `choose_smoothing(K, shifts, sigmas, *, separate=False,
  fill_masked=False, shift_correlation=None, search_range=1e6)`,
  returning a `SmoothingChoice` (`lam_strain`, `lam_density`,
  `log_evidence`, `at_lower_bound`, `at_upper_bound`,
  `n_evaluations`), and `bayesian_log_evidence(K, shifts, sigmas,
  lam_strain, lam_density=None, *, fill_masked=False,
  shift_correlation=None)`. The evidence is the probability of the
  measured shifts given the weights, with the fields integrated out
  under the smoothness prior read as an intrinsic Gaussian Markov random
  field: (N - 1)/2 (log lam_s + log lam_n) - 1/2 log det A - 1/2 F, up
  to a constant, with A the posterior precision and F the objective at
  the solution. `choose_smoothing` maximizes it (one weight for both
  fields, or two with `separate=True`) over a range set by the data
  precision of one pixel, so the range does not depend on the units.
  Method: D. J. C. MacKay, "Bayesian interpolation", Neural Computation
  4, 415 (1992), doi:10.1162/neco.1992.4.3.415. A weight whose evidence
  is within 0.001 of the best at the end of the range is flagged.
- `bayesian_map_inversion(..., shift_correlation=None)`: correlations
  between the shift errors of different modes, in the forms
  `MultiModeModel.invert` takes. The data term of each pixel uses the
  inverse of S_p = D_p R_p D_p; a missing mode is removed from the pixel
  (its correlations set to zero, its weight to zero); a NaN in a
  pixel's matrix makes the whole pixel missing (needs
  `fill_masked=True`).
- `ThreeCauseModel.invert`: an infinite sigma leaves that mode out at
  that pixel, and the model check there counts only the other modes, as
  in `MultiModeModel` since 0.16.0. A pixel with fewer than three
  usable modes is refused.
- `design_references(..., fit_offset=True)`: greedy picks for the
  calibration with a fitted offset, maximizing det(F) / F_cc (the
  information about the two lever arms with the offset as a nuisance
  parameter: the determinant rule of the through-origin design, applied
  to the lever arms alone).
- `load_spectrum_table(..., decimal=".")` and
  `load_map_table(..., decimal=".")`: `decimal=","` reads numbers
  written with a decimal comma; the default delimiter is then a
  semicolon if the last line has one, and whitespace otherwise.
- README examples 20 (choosing the smoothing) and 21 (smoothing with
  correlated errors); examples 7, 10 and 16 show the new options (see
  Changed).

### Changed

- `bayesian_map_inversion`: when every pixel has the same data
  precision and no value is missing (one sigma per mode, and one
  correlation matrix if any), the maps are solved in the eigenvectors
  of the pixel lattice instead of by a sparse LU solve. Map only,
  measured on this machine: 64 x 64 pixels 0.030 s -> 0.0010 s,
  200 x 200 pixels 1.99 s -> 0.0094 s. On the test inputs the maps
  agree with 0.16.0 to a relative 1.4e-13 (rounding); the posterior
  sigmas are computed as before. Per-pixel sigmas and missing values use
  the unchanged sparse path.
- `bayesian_map_inversion(..., posterior_sigma=True)`: the `max_dense`
  limit applies only where the sigmas need one sparse solve per unknown
  (per-pixel sigmas or missing values). With one sigma per mode they
  come from the lattice eigenvectors at any size (7 ms for 200 x 200
  pixels). Before, maps above 2048 pixels were refused in both cases.
- README examples 7, 10 and 16 print one more line each (the new
  `fit_offset=True` design, an infinite sigma in `ThreeCauseModel`, a
  table with decimal commas); their earlier lines are unchanged.
  Examples 1 to 19 otherwise print the same output as with 0.16.0, and
  so do the three tutorials. The example 5 text now says how the map
  is solved and that `choose_smoothing` exists.
- Results of other existing calls are unchanged: a set of 15 calls
  covering `bayesian_map_inversion` (per-pixel sigmas, filled gaps),
  `SeparationModel` (with a correlation, and the graphene set),
  `MultiModeModel`, `ThreeCauseModel` (finite and NaN sigmas, with and
  without correlations), `design_references` and `load_map_table`
  gives bit-identical output under 0.16.0 and 0.17.0, apart from the
  lattice-path maps above.

### Fixed

- `SeparationModel` refused a lever-arm matrix only when its
  determinant was exactly zero. Before: `ModeCoefficients` with rows
  (0.1, 0.3) and (0.7, 2.1), which are proportional, has a determinant
  of 3.9e-17 after rounding, and shifts of 1 and 2 cm^-1 gave a strain
  of 3.9e16 with only a condition-number warning. After: refused, with
  the unit-free rank test `MultiModeModel` uses (which refused this
  matrix already). A matrix that is exactly singular is refused as
  before; one in very different units (density in m^-2) is still
  accepted. Test:
  `test_separation_model_refuses_a_numerically_singular_matrix`.
- `bayesian_map_inversion(..., posterior_sigma=True)` refused a 70 x 70
  map with one sigma per mode (9800 unknowns, above `max_dense` = 4096)
  although its exact sigmas cost milliseconds. Test:
  `test_lattice_posterior_sigmas_need_no_max_dense`.

### Not included

- Smoothness weights that change across the map, and any check that a
  map really changes gradually: `choose_smoothing` assumes both the
  error bars and the gradual change, and cannot test them.
- Peak-fit error bars for noise that is correlated between neighboring
  spectral points: they would need a model of that correlation, which
  one fit window is too short to estimate reliably.
- A joint fit of two overlapping Voigt peaks: it needs its own checks
  (derivatives, recovery of noiseless peaks, error bars against seeded
  repeats), which have not been done.
- Resampling spectra onto a common axis in `load_map_table`: the
  interpolation would correlate the noise of neighboring points, which
  the fit error bars do not cover. Vendor binary formats: their layouts
  are not openly specified, and there are no sample files to test a
  reader against.
- A calibration fitted for all modes together with correlated errors,
  and a model check of `multimode_with_calibration` that includes the
  calibration uncertainty: both would change several tools at once and
  have not been worked out and tested.
- `region_mean`, `region_contrast` and `region_profile` for three or
  more modes.

### Checks (tests)

- New `tests/test_v017.py` (15 tests). Test count: 162 -> 177. The full
  suite also passes with the oldest allowed dependencies (NumPy 1.22.0,
  SciPy 1.8.0) on Python 3.9.
- Evidence: differences between two pairs of weights equal those of
  the dense covariance form N(s; 0, S + K Q^-1 K^T) with a proper prior
  Q + delta I, extrapolated to delta = 0 (to 2e-6; measured 9e-9 to
  3.5e-7), without and with correlations and with missing values; the
  lattice and LU paths agree (measured 5.7e-14); a constant added to
  both fields changes nothing (measured 0). On 200 maps drawn from the
  prior with known weights, the mean score at the true weights is
  within 4 standard errors of zero (measured 1.8 and 1.5) and 58
  standard errors below zero at four times the true weight;
  `choose_smoothing` recovers log lam without bias over 60 maps
  (measured 1.7 and 0.9 standard errors).
- Correlated map inversion: at lam = 0 it equals `MultiModeModel` with
  the same correlation (relative 1e-10; measured 6.5e-15); at lam > 0,
  with per-pixel sigmas, per-pixel correlation matrices and missing
  values, maps and posterior sigmas equal a dense whitened
  least-squares solve built in the test (relative 1e-9; measured
  1.3e-13); the identity correlation gives the independent-error
  result (measured 1.9e-14).
- `ThreeCauseModel` with an infinite sigma equals the model without
  that mode (measured: identical), with and without correlations.
- `design_references(..., fit_offset=True)`: on the candidates of
  README example 7 its picks reach the best determinant of an
  exhaustive search for 3 to 6 picks (measured: identical); the
  through-origin picks are 2.05 to 4.31 times worse for the offset fit.
- Decimal commas: tab- and semicolon-separated tables load to the same
  arrays as the decimal-point table, bit for bit.
- Changed test: `test_bayesian_refusals` (tests/test_v06.py) asked for
  posterior sigmas of an 80 x 80 map with one sigma per mode and
  expected a refusal. That refusal now applies only where one solve per
  unknown is needed, so the test passes per-pixel sigmas.

## 0.16.0 (2026-11-10)

Correlated shift errors between any number of modes, shot-noise error
bars for the Voigt fit, a model check that counts only the modes with
information, two argument checks, and a CI fix.

### Added

- `MultiModeModel.invert(shifts, sigmas, shift_correlation=None)`,
  `ThreeCauseModel.invert(..., shift_correlation=None)` and
  `multimode_with_calibration(..., shift_correlation=None)`: the
  correlations between the shift errors of different modes, for example
  from a joint fit of two overlapping peaks. Given as an (m, m)
  correlation matrix, one matrix per pixel (map shape + (m, m)), or a
  dict `{(i, j): r}` of 0-based mode pairs with r a number or a map
  (`{(0, 1): fits.shift_correlation}`). The estimate is then the
  generalized least-squares solution with the full shift covariance
  S = D R D: x = (K^T S^-1 K)^-1 K^T S^-1 s, covariance
  (K^T S^-1 K)^-1, chi-square r^T S^-1 r with m - 2 (or m - 3) degrees
  of freedom. The calibration part of `multimode_with_calibration` uses
  the derivative dx/dK_mj = A^-1 (e_j (W r)_m - (K^T W)_m x_j) with
  W = S^-1. Needs sigmas; a matrix that is not symmetric, has a
  diagonal other than 1, an entry outside [-1, 1] or is not positive
  definite is refused; NaN marks a masked pixel. None (default) runs
  the unchanged code.
- Validation: with two modes it equals `SeparationModel` with the same
  correlation (relative 1e-12 for the maps, 1e-10 for the error bars)
  and K^-1 S K^-T; with five modes and random per-pixel correlation
  matrices it equals a whitened `numpy.linalg.lstsq` solve built in the
  test (relative 1e-9), for two and three causes; zero correlations
  give the independent-error results; the calibration part equals that
  from a finite-difference Jacobian of the re-solve (relative 1e-6). On
  20000 seeded draws of correlated noise the spread matches the error
  bars (measured within 1 %) and 4.965 % of the p-values fall below
  0.05; ignoring the correlation understates the density error bar
  (0.0604 against a sandwich-formula value of 0.0708 and a spread of
  0.0703) and leaves only 1.1 % of the p-values below 0.05.
- `fit_voigt(..., noise="varying")`: White's sandwich error bars, as
  `fit_lorentzian` has had since 0.14.0. On 600 seeded shot-noise
  spectra of one Voigt peak (400 counts high on 30), the spread of the
  fitted center is 1.62 times the default error bar and 1.02 times the
  new one; the error bars equal the sandwich built from an independent
  finite-difference Jacobian (relative 1e-5). The default is unchanged.
- README example 19 (correlated errors with three peaks).

### Fixed

- `MultiModeModel.invert` with an infinite sigma (zero weight for that
  mode at that pixel) checked the pixel with m - 2 degrees of freedom
  although only the modes with a finite sigma carry information.
  Before: with `K` of four modes, sigmas (0.1, 0.1, inf, 0.1) and the
  fourth shift 0.5 cm^-1 off, p = 1.26e-5; with three modes and one
  infinite sigma (no check possible), p = 1.0. After: p = 2.03e-6, the
  p-value of the three-mode model without that mode (relative 1e-10),
  and NaN for the three-mode case. The estimates do not change. A pixel
  with a single finite sigma was refused only when the rounding of
  a11 a22 - a12^2 came out zero or negative; before, 669 of 2000 random
  lever-arm matrices returned finite values (for example strain
  -0.125 +/- 1.0e6), after, all 2000 are refused. Tests:
  `test_infinite_sigma_checks_only_the_remaining_modes`,
  `test_a_single_usable_mode_is_always_refused`.
- `compare_mode_sets` with a `mode_names` list longer than the number
  of modes labeled the subsets with its first names (wrong whenever
  the list does not match the rows of `K`); a shorter list raised
  `IndexError`. Both now raise `ValueError`. Test:
  `test_compare_mode_sets_refuses_names_of_another_length`.
- `design_references` with a fractional `n_pick` (2.7) picked 2 states
  without saying so; it now raises `ValueError`. Test:
  `test_design_references_refuses_a_fractional_n_pick`.
- Tests: `test_model_violation_is_flagged` ended in
  `assert ... or True` and so could not fail. It now checks that the
  rows that later get the hidden shift are not flagged before it
  (smallest p-value 0.014, asserted above 1e-4).
- CI: GitHub's `ubuntu-latest` runner is now Ubuntu 26.04, which has
  no Python 3.9, so every run of the test workflow failed. Its two jobs now run
  on `ubuntu-24.04`. The publish workflow is unchanged.

### Changed

- Results of existing calls are unchanged: a set of 15 calls covering
  `MultiModeModel` (scalar and per-pixel sigmas, NaN, no sigmas, two to
  four modes), `ThreeCauseModel`, `compare_mode_sets`,
  `design_references`, `multimode_with_calibration` (with and without
  sigmas), `fit_voigt` and `bayesian_map_inversion` gives bit-identical
  output under 0.15.2 and 0.16.0, and README examples 1 to 18 and the
  three tutorials print the same output.
- `MultiModeModel.invert` docstring: without sigmas, the sigma maps (not
  only `chi2_map`) assume unit shift errors.
- README: the new options in the package list, example 18 mentions
  `fit_voigt`, new refusals, test descriptions, corrections and limits.

### Tests

- New `tests/test_v016.py` (14 tests); one strengthened assertion in
  `tests/test_multimode.py`. Test count: 148 -> 162. The full suite
  also passes with the oldest allowed dependencies (NumPy 1.22.0, SciPy
  1.8.0) on Python 3.9.

## 0.15.2 (2026-10-24)

Documentation only. No code path changed, and every result is the same
as in 0.15.0 and 0.15.1. An independent check of 0.15.1 against the
revised source paper found three statements that said more than the
paper does. They are corrected in the `mos2_a1_2la()` docstring and in
the README.

### Fixed

- The 3.7 sign-reversal threshold and the 16% bound hold "with the
  computed parameters", as the paper says. 0.15.1 left that out. The
  text now adds that at the low end of the range the paper considers
  for the overtone's strain response the threshold is 0.53 times the
  rate, and that with all its stated input uncertainties any response
  up to half the rate still gives an electron excess in 98% of its
  samples.
- "Never been measured" (README) and "no gated measurement ... exists"
  (docstring) now read "no measurement ... is known", which is what
  the paper states.
- README: "whatever this arm is" now reads "for any non-zero overtone
  arm", as in the docstring and the paper.

### Changed

- `mos2_a1_2la()` docstring and README: they now say that the source
  paper itself applies the set outside its stated conditions, to
  tip-enhanced maps taken with 785 nm excitation on a gold substrate
  (Krayev et al., Appl. Phys. Lett. 128, 203102 (2026)).

## 0.15.1 (2026-10-24)

Documentation and metadata only. No code path changed, and every
result is the same as in 0.15.0.

### Changed

- The source paper was revised and retitled. References in the
  package docstring, in `mos2_a1_2la()`, in `mos2_eprime_a1()` and in
  the README now give the new title, "Two Raman peaks and transistor
  thresholds quantify the fixed negative charge at etched edges of
  monolayer MoS2" (under review), and the paper's data concept DOI
  10.5281/zenodo.21670315 (it resolves to the latest version) in place
  of the version DOI 10.5281/zenodo.21778170.
- `mos2_a1_2la()` docstring and README: the bound on the unmeasured
  2LA(M) doping response now also says that only a response above 3.7
  times the frequency-scaled A'1 rate reverses the sign of the edge
  result, as the revised paper states. The 16% figure is unchanged
  (2.27e12 to 2.63e12 cm^-2 in the source study's archived results).
- `mos2_a1_2la()` docstring and README: a second caveat from the
  revised paper. A direct strain measurement on five monolayer WSe2
  devices (Michail et al., ACS Appl. Mater. Interfaces 16, 49602
  (2024)) gives an overtone-to-A'1 ratio of 1.8 where the same
  calculation gives 4.8, so the computed strain arms are likely too
  large. The shipped values are unchanged.
- README and `tests/test_mos2_sets.py`: the paper is under review, so
  its separations are no longer called "published". The reference
  test now checks for the concept DOI.

## 0.15.0 (2026-10-18)

Profiles across an edge with the covariance between bins, the extra
charge per unit length of edge, exact Bayesian error bars without a
dense inverse, two unit dependences fixed, and CI-robust tests of the
stacked map fit.

### Added

- `region_profile(coefficients, dw1, dw2, sigma1, sigma2, coordinate,
  bins, *, mask=None, shift_correlation=None, ref_sigma=None)`,
  returning a `RegionProfile`: the mean strain and density in bins of a
  coordinate (for example the distance from an edge), each bin with the
  error budget of `region_mean` (shift noise, calibration, reference
  frequencies, homogeneity check), plus the covariance between all bins
  (`covariance`, `covariance_shifts`, `covariance_calibration`,
  `covariance_reference`, shape (R, 2, R, 2)). The bins share the lever
  arms and the reference frequencies, so their errors are correlated:
  calibration covariance sum_m (x_i^T C_m x_j) k_m k_m^T between bins i
  and j, reference covariance K^-1 diag(u1^2, u2^2) K^-T for every
  pair, no shift covariance (different pixels). Propagation as in JCGM
  100:2008 (GUM), 5.2.2, Eq. (13), first order in the calibration.
- `RegionProfile.combination(strain_weights, density_weights)` (any
  weighted sum of the bins, with its error parts, as a new
  `LinearEstimate`), `RegionProfile.integrated_excess(bulk,
  quantity="density", widths=None)` (sum over the other bins of width
  times value minus the bulk value: across a straight edge, the excess
  per unit length of edge; the reference error cancels) and
  `RegionProfile.contrast(i, j)` (bin i minus bin j, as
  `region_contrast` gives it).
- Validation: each bin equals the mean of the per-pixel
  `SeparationModel.invert` maps (1e-14) and `region_mean` on that bin
  (relative 1e-12); the cross-bin calibration covariance equals that
  from a finite-difference Jacobian of an independent re-solve
  (relative 1e-6); combinations equal c^T C c (relative 1e-10); the
  integrated excess equals the sum by hand (1e-13), its shift part a
  pixel-level linear form (1e-10) and its calibration part finite
  differences (1e-6); `contrast` equals `region_contrast` (1e-12). Over
  300 seeded trials that repeat calibration, map noise and reference
  error, the spread of the excess and of a bin mean is within 15 % of
  the error bars (measured 3 % and 4 %), and the measured correlation
  of two bins (0.988) matches the reported one (0.987).
- README: the profile and its refusals in the package list, a third
  tutorial, test descriptions, corrections and limits.

### Fixed

- `bayesian_map_inversion` depended on the units of the lever arms.
  Before: with the density column in cm^-2 (K / [1, 1e13]), the maps of
  the test problem differed from an independent dense solve by a
  relative 6.1e-4 (density) and 1.4e-4 (strain), and with K * [1, 1e6]
  by 8e-13. After: 1.1e-15 and 6.7e-16 (density in cm^-2). When the
  column norms of K differ by more than 2^10, the problem is solved for
  density / t with t a power of two (exact rescaling) and scaled back.
  Smaller ratios (all shipped sets, all README examples) run the
  unchanged code. Test:
  `test_bayesian_map_does_not_depend_on_the_density_unit`.
- `MultiModeModel`, `ThreeCauseModel` and `bayesian_map_inversion`
  refused a well-separating lever-arm matrix as "rank < 2" ("rank < 3")
  when the density was in m^-2 (arms near 1e-17 cm^-1 per m^-2; also
  for K / [1, 1e15]), and `compare_mode_sets` returned `[]` for it
  instead of three subsets. The rank is now judged on K with unit-length
  columns (`_has_full_column_rank`), as `calibrate_lever_arms` does
  since 0.14.0. After: the results equal those in 1e13 cm^-2, rescaled
  (measured relative differences below 1e-14); a rank-deficient matrix
  is still refused in any unit. Test:
  `test_rank_tests_do_not_depend_on_the_units`.
- Documentation and tests: `fit_map` was documented (module docstring,
  README) to give "bit for bit" the numbers of the per-pixel loop over
  `fit_two_modes`, and nine tests demanded exact equality between the
  stacked and the single-spectrum fits (and between `ThreeCauseModel`
  runs on stacks of different length). That held on the machine of
  0.14.0 but is not guaranteed on another CPU, because the stacked and
  the single products are different NumPy/BLAS calls. Demonstration:
  changing the counts of the test map by one unit in the last place
  flips the mask reason code of 1 or 2 of its 18 peak-free pixels
  between 3 and 4 (joint fits of pure noise run away to centers of
  1e20 to 1e76 cm^-1 along a chaotic path). The docs now say "up to
  rounding"; the tests compare shifts to 1e-4 of their error bar and
  error bars to a relative 1e-5 (derived from the stopping rule: a stop
  one step earlier or later moves a parameter by at most about
  1e-6 sqrt(n - p) of its error bar), compare mask decisions exactly on
  pixels with peaks (whose decisions are checked to be far from every
  threshold), and no longer compare peak-free pixels. Measured on this
  machine the outputs are still identical.

### Changed

- Results of existing calls are unchanged: a set of 21 calls covering
  fitting (both baselines, joint, `min_snr`, `noise="varying"`, Voigt),
  `fit_map`, the two-mode, multimode, three-cause and Bayesian
  inversions, `compare_mode_sets`, calibration (with and without
  offset), planning, both propagation tools, `region_mean`,
  `region_contrast` and the thermometer gives identical output under
  0.14.0 and 0.15.0, except the Bayesian posterior sigmas (new
  computation, largest relative difference 9.1e-16). README examples 1
  to 18 and the two earlier tutorials print the same output.
- `region_mean` now calls two helpers (`_homogeneity`,
  `_reference_cov`) that hold its former code unchanged, so that
  `region_profile` runs the same checks.
- The `max_dense` refusal of `bayesian_map_inversion(...,
  posterior_sigma=True)` is kept, with a message that no longer speaks
  of a dense inverse.
- Packaging: a new `MANIFEST.in` puts `examples/` (the tutorials),
  `CHANGELOG.md`, `CITATION.cff` and `CONTRIBUTING.md` into the source
  distribution. Before, the tutorial tests skipped when run from it;
  now all 148 tests pass from the unpacked sdist (installed in a fresh
  environment), none skipped. The wheel is unchanged.
- Type hints on the constructors of `MultiModeModel` and
  `ThreeCauseModel` and on the new functions and methods.
- Docstrings: `multimode` notes that the A-optimality ranking of
  `compare_mode_sets` depends on the units (the D-optimality value does
  not change the ranking).

### Performance

- `bayesian_map_inversion(..., posterior_sigma=True)` no longer takes
  the dense inverse of the posterior precision. With one sigma per mode
  and no missing value, the exact diagonal follows from the
  eigen-decomposition of the lattice Laplacian (a Kronecker sum of two
  path Laplacians): two small matrix products. Otherwise it comes from
  one sparse LU factorization and solves against the unit vectors, in
  blocks of 256. Equality with the 0.14.0 dense inverse (kept in the
  tests as the reference, built independently) is checked to
  100 eps cond(A) relative. Measured on a 45 x 45 map (4050 unknowns),
  median of interleaved runs, same machine, `OMP_NUM_THREADS=1`: one
  sigma per mode, 98 times faster (7.4 s to 0.076 s, 5 runs) and 166
  times faster in a second, more loaded session (19.9 s to 0.12 s, 7
  runs); per-pixel sigmas, 2.2 times (7.7 s to 3.5 s) and 3.4 times
  (14.2 s to 4.1 s). The machine was shared with other jobs. The maps
  themselves are unchanged (identical in both versions).

### Tutorials

- `examples/tutorial_edge_profile.py`: calibration, `fit_map` on a
  12 x 24 ribbon map (20 nm pixels), the strain and density profile
  versus the distance from the nearer edge (`region_profile`), the
  correlation between bins, and the extra electrons per micrometer of
  edge (`integrated_excess`), against the naive error bar that treats
  the bins as independent (about 1 s). Its output is pasted at the top
  of the script and in the README; the tutorial test runs it.

### Tests

- New `tests/test_v015.py` (11 tests); the tutorial test also runs
  the new tutorial; nine tests with exact comparisons in
  `test_mapfit.py`, `test_refusals_v0111.py`, `test_v012.py`,
  `test_v013.py` and `test_v014.py` now use the derived tolerances
  described above (`test_fit_map_is_bit_for_bit_the_per_pixel_loop` is
  now `test_fit_map_agrees_with_the_per_pixel_loop`). Test count:
  136 -> 148. The full suite also passes with the oldest allowed
  dependencies (NumPy 1.22.0, SciPy 1.8.0) on Python 3.9.

## 0.14.0 (2026-10-17)

Region means and contrasts with a full error budget, correlated shift
errors, error bars for shot noise, a faster `fit_map`, two tutorials,
and three fixes.

### Added

- `region_mean(coefficients, dw1, dw2, sigma1, sigma2, mask, *,
  shift_correlation=None, ref_sigma=None)` and
  `region_contrast(coefficients, dw1, dw2, sigma1, sigma2, mask_a,
  mask_b, *, shift_correlation=None)`, returning a `RegionEstimate`:
  the mean strain and density of a map region, or region A minus
  region B, with the error split into shift noise (averages down over
  pixels), calibration (from a two-mode `CalibrationResult`; does not
  average down) and reference frequencies (`ref_sigma`; does not
  average down, and cancels exactly in a contrast). `region_mean` also
  tests whether the pixels agree within their error bars (chi-square
  with 2 (N - 1) degrees of freedom, the same in shift space and in
  (strain, density) space) and reports the pixel spread. Validated
  against the mean and per-pixel covariances of
  `SeparationModel.invert`, `separation_with_calibration`, finite
  differences of a re-solve, and seeded Monte Carlo over 400 trials
  that repeat the calibration, the map noise and the reference error
  (spread within 12 % of the reported error bars). Propagation as in
  JCGM 100:2008 (GUM), 5.2.2, Eq. (13).
- `SeparationModel.invert(..., shift_correlation=None)`: the
  correlation of the two shift errors (from a joint fit) enters the
  error bars through the full 2 x 2 shift covariance. Zero gives the
  old result bit for bit. On 400 repeats of two overlapping E' + A'1
  peaks the density error bar without the correlation is 27 % above
  the actual spread; with it, it matches (tutorial 2).
  `separation_with_calibration` passes it through.
- `MapFitResult.shift_correlation`: the correlation of the two shift
  errors per pixel (the joint fit's value, 0 for separate window fits,
  NaN where masked).
- `noise="varying"` in `fit_lorentzian`, `fit_two_modes` and
  `fit_map`: error bars from the heteroskedasticity-consistent
  ("sandwich") covariance of H. White, Econometrica 48, 817 (1980),
  for spectra whose noise level changes along the axis, as shot noise
  does. Fitted values are unchanged. On 600 seeded Poisson spectra the
  center scatter is 1.7 times the default error bar and within 10 % of
  the new one; checked also against an independent finite-difference
  sandwich (relative 1e-5). The default, `noise="constant"`, is
  unchanged.
- README example 18 (shot noise) and a "Tutorials" section.

### Fixed

- `calibrate_lever_arms`, `plan_calibration` and `design_references`
  judged identifiability from the raw singular values of the design,
  which depends on the units. Before: the six-state design of the
  tests with the density in cm^-2 raised `ValueError: reference states
  are collinear ...` (`plan_calibration` returned
  `identifiable=False`). After: it gives the arms of the fit in 1e13
  cm^-2, rescaled (A'1 density arm -2.2798e-13 per cm^-2 against
  -2.2798 per 1e13 cm^-2; relative 1e-10). The test is now made on the
  design with unit-length columns (also with `fit_offset=True`). Test:
  `test_calibration_does_not_depend_on_the_density_unit`,
  `test_planning_does_not_depend_on_the_density_unit`.
- `bayesian_map_inversion(..., fill_masked=True)`: the same unit
  dependence in its pooled-information check. Before: a lever-arm
  matrix with the density column in cm^-2 raised `ValueError: ... their
  pooled information matrix is singular`. After: the filled pixel's
  density is 0.50185398920 (x 1e13 cm^-2), against 0.50185398920 with
  the density in 1e13 cm^-2 (largest relative difference over the map
  2.5e-7). Test:
  `test_bayesian_fill_masked_does_not_depend_on_the_density_unit`.
- `compare_mode_sets` with `subset_size` 0, 1 or larger than the
  number of modes returned `[]`; it now raises `ValueError` (also for
  a non-integer size, which raised `TypeError`). Test:
  `test_compare_mode_sets_refuses_a_subset_size_it_cannot_rank`.
- Documentation: the `fitting` module, the README "What is in the
  package" and "Limits" said the peak-fit error bars are reliable when
  the residuals are dominated by uncorrelated noise. With shot noise
  (uncorrelated, but larger on the peak than on the background) they
  are too small: by a factor of 1.7 for a peak 400 counts high on a
  30-count background (README example 18: scatter 0.0405 cm^-1, error
  bar 0.0239 cm^-1). The text now states the same-noise-level
  assumption, and `noise="varying"` is the remedy.

### Changed

- New refusals: `shift_correlation` outside [-1, 1], infinite, given
  without both sigmas, or of a shape that does not fit the map; an
  unknown `noise` name; the region refusals listed in the README.
- Type hints for the new `noise` parameters and return types for
  `compare_mode_sets` and `separation_with_calibration`.
- Results of all existing calls are unchanged: a set of 35 calls
  covering fitting (both baselines, joint and separate, `min_snr`,
  `fwhm_range`, Voigt), `fit_map`, the two-mode, multimode, three-cause
  and Bayesian inversions (scalar, per-pixel, `fill_masked`),
  calibration (all sigma forms, with and without offset), planning,
  both propagation tools and the thermometer gives bit-identical
  output under 0.13.1 and 0.14.0, and README examples 1 to 17 print
  the same output.

### Performance

- `fit_map` fits all pixels of a block together: the
  Levenberg-Marquardt loop of `fit_lorentzian` (and of the joint fit)
  is stacked over pixels, with each per-pixel matrix product, solve
  and inverse made by the same NumPy call as before, so every output
  (shifts, error bars, `ok`, reason codes) is bit for bit that of the
  0.13.1 per-pixel loop. The test keeps that loop as the reference and
  checks equality on noisy maps with peak-free and broken pixels, both
  baselines, joint and separate fits, and `min_snr`/`fwhm_range`.
  Measured on a 30 x 40 map with 281 points per spectrum (median of 7
  interleaved runs, same machine, `OMP_NUM_THREADS=1`): 6.6 times
  faster with the constant baseline (1.07 s to 0.16 s), 5.4 times with
  the linear baseline (1.04 s to 0.19 s) and 4.2 times with
  `joint=True` (2.16 s to 0.51 s). The machine was shared; repeated
  measurements gave 5.2 to 7.2, 4.7 to 6.8 and 3.3 to 4.2 times. Memory stays bounded (blocks of 1024 pixels).

### Tutorials

- `examples/tutorial_edge_charge.py`: calibration from an unknown
  starting state, `fit_map` on a ribbon map, then interior and edge
  means and the edge-minus-interior contrast with the full error
  budget (about 1 s).
- `examples/tutorial_overlapping_peaks.py`: separate-window bias,
  joint fit, inversion with and without the shift correlation, and a
  400-repeat check of the error bars (about 1 s).
- Their output is pasted at the top of each script and in the README;
  a test runs both and checks it.

### Tests

- New `tests/test_v014.py` (22 tests). Test count: 114 -> 136. The
  full suite also passes with the oldest allowed dependencies (NumPy
  1.22.0, SciPy 1.8.0) on Python 3.9.

## 0.13.1 (2026-10-10)

Citation corrections and packaging.

### Fixed (documentation)

- `graphene_g_2d_lee2012` docstring: the Fermi-level relation quoted "for
  holes" was the electron one. Froehlicher and Berciaud, Phys. Rev. B
  91, 205413 (2015) give `E_F = -18 dw_G - 83` (meV, holes, E_F <=
  -100 meV, their Eq. 10) and `E_F = 21 dw_G + 75` (electrons, E_F >=
  100 meV, Eq. 9). Both are now quoted. No code used the relation.
- `mos2_eprime_a1` reference and README: the mode frequencies 385.0
  and 403.0 cm^-1 used to convert the Grueneisen parameters are rounded
  monolayer values. Michail et al., Appl. Phys. Lett. 108, 173102 (2016)
  place their strain-doping origin at 384.6 and 402.7 cm^-1, which gives
  the same strain arms (-4.31 and -2.50 cm^-1 per percent) to the digits
  shipped. The numbers are unchanged.
- Packaging: the license is now given as the SPDX expression
  `license = "Apache-2.0"` with `license-files = ["LICENSE"]`, and the
  old license table and license classifier are gone. Building no longer
  prints setuptools' deprecation warnings (their support ends on
  2027-02-18). Building from source now needs setuptools 77 or newer;
  installing the package is unchanged.

## 0.13.0 (2026-10-10)

Reading instrument text exports, calibrating without knowing the
starting state, and three silent failures fixed.

### Added

- `load_map_table(path, usecols=(0, 1, 2, 3), delimiter=None,
  decimals=None)`: reads a map from a plain four-column text table
  (stage x, stage y, wavenumber, counts), the layout many mapping
  programs export, in any line order and with the wavenumber in either
  direction; rebuilds the pixel grid from the stage positions and
  returns `(wavenumber, cube, x_positions, y_positions)`. Refuses a
  scan that is not a complete rectangle, a pixel with its own axis or
  number of points, repeated or non-finite wavenumbers and non-finite
  positions. `load_spectrum_table` reads a two-column spectrum the same
  way. Tests: exact (bit for bit) recovery of independently built
  arrays from files written line by line, and `fit_map` on the loaded
  cube equal to `fit_map` on the original cube bit for bit.
- `calibrate_lever_arms(..., fit_offset=True)`: one free offset per
  mode, so strain and density need to be known only relative to the
  starting state and the shifts may be absolute peak positions. New
  `CalibrationResult` fields `offset`, `offset_sigma` and `full_cov`
  (None for the default fit). `cov` and `K_sigma` include the offset
  uncertainty, so the propagation tools take the result unchanged.
  Checked against `numpy.linalg.lstsq`, the Frisch-Waugh-Lovell closed
  form of the covariance, the closed-form bias of the through-origin
  fit, and seeded Monte Carlo. `plan_calibration` and
  `repeats_for_sigma` take `fit_offset=True` as well.
- `calibrate_lever_arms`: one error bar per point, shape (n,), for a
  single mode passed as (n,). Before, this stopped with NumPy's
  "operands could not be broadcast" error.
- README examples 16 (reading an instrument export) and 17
  (calibration with an unknown starting state), with the output they
  print.

### Fixed

- `load_spectrum_csv` accepted a wavenumber axis containing NaN or
  infinity. Before: the axis 400, nan, 402, 403 loaded as
  `[400, nan, 402, 403]` (and 400, 401, inf as `[400, 401, inf]`).
  After: `ValueError: wavenumber axis contains NaN or infinite
  values`. Test: `test_load_spectrum_csv_refuses_non_finite_axis`.
- `fit_map` with a NaN (or infinite) `ref1`/`ref2`: before, `ok` was
  True at all pixels and `n_masked` 0 while every shift was NaN (6 of
  6 pixels on the test map); `fit_two_modes` returned a NaN shift.
  After: `ValueError` before any pixel is fitted. Test:
  `test_fit_map_refuses_a_non_finite_reference`.
- `bayesian_map_inversion` with `lam_strain` or `lam_density` NaN or
  infinite: before, all-NaN maps with only SciPy's
  `MatrixRankWarning` ("Matrix is exactly singular"); after,
  `ValueError` that suggests a large finite weight. Test:
  `test_bayesian_refuses_non_finite_smoothness_weights`.
- Documentation: `MultiModeResult.condition_number` is the condition
  number of the unweighted K (the docstring said "weighted" for scalar
  sigmas; the value is unchanged); `fit_voigt`'s default start has a
  Gaussian FWHM equal to the width estimate and a Lorentzian FWHM of
  half of it (the docstring said "split evenly"); the `fitting` module
  docstring now quotes the 1e-6 tolerance the tests use for amplitude
  and baseline; `SeparationResult.density` is in the lever-arm unit
  (the docstring said cm^-2).

### Changed

- Clearer messages: `load_map_csv` with a NaN or infinite wavenumber
  (it said pixel (0, 0) "carries a different wavenumber axis than
  pixel (0, 0)"); non-numeric fields in `load_spectrum_csv` and
  `load_map_csv` (now with the line number); `MultiModeModel.invert`
  and `ThreeCauseModel.invert` with the wrong number of sigmas or
  shift maps of different shapes (before: NumPy reshape or stack
  errors); `SeparationModel.invert` with maps of different shapes (now
  with the shapes); `calibrate_lever_arms` with sigmas of a shape that
  fits neither the points nor the modes. All are still `ValueError`.
- Type hints on `fit_two_modes`, `fit_map`, `bayesian_map_inversion`,
  `calibrate_lever_arms`, the planning functions and the file loaders;
  a docstring for `BayesianMapResult`.
- Results of all existing calls are unchanged: a set of 0.12.0 calls
  covering fitting (both baselines, joint and separate, `min_snr`),
  the two-mode, multimode, three-cause and Bayesian inversions,
  calibration (all sigma forms), planning and both propagation tools
  gives bit-identical output under 0.12.0 and 0.13.0, and all README
  examples 1 to 15 print the same output.
- README: examples 16 and 17; updated package list, refusals, test
  descriptions, corrections and limits.

### Tests

- New `tests/test_v013.py` (18 tests). Test count: 96 -> 114. The
  full suite also passes with the oldest allowed dependencies (NumPy
  1.22.0, SciPy 1.8.0).

## 0.12.0 (2026-09-30)

Overlapping peaks, pixels without a peak, gaps in smoothed maps, and
calibration uncertainty for any number of modes.

### Added

- `fit_two_modes(..., joint=True)` and `fit_map(..., joint=True)`: the
  two peaks are fitted together (two Lorentzians on one shared
  constant or linear baseline) over the range spanned by both windows,
  starting from the separate window fits. This removes the pull of one
  peak's tail on the other's fitted center, listed as a limit until
  now (0.0795 and -0.0279 cm^-1 on the noiseless pair of README
  example 13; 0 to printed precision with `joint=True`). The
  correlation of the two fitted centers is reported in the new
  `PeakFit.center_correlation` (NaN for single-peak fits). Default
  `joint=False` is unchanged.
- `fit_map(..., min_snr=None, fwhm_range=None)`: optional checks that
  each fitted peak height is at least `min_snr` times its error bar,
  and that both widths lie in `fwhm_range`. They catch pixels without
  a peak, where a fit to pure noise can converge on a spike and return
  a precise-looking shift (+9.92 +/- 0.05 cm^-1 in README example 12).
- `MapFitResult.reason` and `MASK_REASONS`: why each pixel was masked.
- `bayesian_map_inversion`: `sigmas` may be an (m, H, W) array (one
  error bar per mode and pixel), lifting the "one error value per mode"
  limit; and `fill_masked=True` treats NaN shifts or error bars as
  missing measurements that the smoothness prior fills from the
  neighbors (needs both smoothness weights > 0 and unmasked data
  that fix both fields; refused otherwise). Default behavior is
  unchanged.
- `multimode_with_calibration(calibration, shifts, sigmas)`: the
  calibration-uncertainty propagation of `separation_with_calibration`
  for any number of modes, using the exact derivative of the weighted
  least-squares estimate, dx/dK_mj = w_m A^-1 (e_j r_m - K_m^T x_j),
  which involves the residual r. Lifts the "two modes only" limit.

### Fixed

- `fit_map` kept pixels whose fitted peak height was negative (a dip,
  typically a fit to noise). They are now masked (reason code 5).
- `ThreeCauseModel.invert` failed on the whole map, with the message
  "weighted design matrix is singular", when any pixel had a NaN error
  bar (as `fit_map` gives for masked pixels). Such pixels, and pixels
  with a NaN shift, now come out as NaN, as in `MultiModeModel`.
- `SeparationModel.invert` accepted negative `sigma1`/`sigma2`, and
  `compare_mode_sets` negative `sigmas`; the sign was squared away.
  Both now raise `ValueError` (NaN still passes as a masked pixel in
  `SeparationModel`; zero is still allowed there).
- `SeparationModel` and `MultiModeModel` with a NaN or infinite lever
  arm stopped with numpy's "SVD did not converge"; they now say that
  the coefficients must be finite (still a `ValueError`).
- `compare_mode_sets` did not validate its inputs. A zero or NaN
  sigma returned NaN variances (ranked first, since NaN sorts to the
  front), an infinite sigma or a NaN lever arm stopped with numpy's
  `LinAlgError`, an infinite lever arm silently dropped every subset
  containing that mode, and a 1-D `K` returned an empty list. It now
  refuses sigmas that are not finite and positive, a non-finite `K`
  and a `K` that is not (m, 2), with a `ValueError` that says which.

### Behavior changes

- `fit_map`, default settings: pixels with a negative fitted height
  are masked. Before/after on README example 12 (20 peak-free
  pixels): 6 kept before, 3 kept now (0 with `min_snr=3`); all 20
  pixels with real peaks are kept, with unchanged numbers. Pixels
  with positive fitted heights give bit-identical results.
- `SeparationModel.invert(0.1, 0.2, -0.1, 0.1)` with `mos2_a1_2la()`
  returned a strain error bar of 0.0048 %; it now raises `ValueError`.
  `compare_mode_sets` with a negative sigma likewise.
- `compare_mode_sets(K, sigmas)` with the three-mode `K` of README
  example 4 (checked by running 0.11.1 and 0.12.0):
  - sigmas `[0, 0.1, 0.12]` or `[nan, 0.1, 0.12]`: before, 3 subsets
    with `var_strain = var_density = nan` for the first; now
    `ValueError: sigmas must be finite and positive`.
  - sigmas `[inf, 0.1, 0.12]`: before, `LinAlgError: Singular
    matrix`; now the same `ValueError`.
  - a NaN lever arm: before, `LinAlgError: SVD did not converge`; now
    `ValueError: K must be finite`.
  - an infinite lever arm in mode 1: before, a 1-subset ranking
    (modes 2 and 3 only) with no error; now `ValueError: K must be
    finite`.
  - a 1-D `K` of length 3: before, an empty list; now
    `ValueError: K must have shape (m, 2)`.
- `ThreeCauseModel.invert` with a NaN error bar at one pixel: before,
  `ValueError` for the whole map; now NaN at that pixel only, and
  bit-identical results elsewhere.
- `bayesian_map_inversion` with a NaN in scalar `sigmas`: before, NaN
  maps without an error; now refused unless `fill_masked=True`.

### Changed

- The draft paper in `paper/` (a planned Journal of Open Source Software
  submission) is no longer kept in the repository.
- README: examples 12-15 for the new features, each with the output
  it printed; updated refusals, test descriptions, corrections and
  "Limits" (lifted: one error value per mode in the Bayesian
  inversion, the separate-window tail bias as the only option, two
  modes only for calibration propagation; added: filled pixels are
  interpolations, the joint fit needs a span without a third peak and
  its center correlation is not used by the inversion, the
  calibration part is an error common to the whole map, the
  `fit_map` thresholds are the user's choice).
- `bayesian`, `mapfit`, `fitting`, `propagate` module docstrings
  updated accordingly.

### Tests

- New `tests/test_v012.py` (19 tests; see the README section "How the
  results are checked"). Test count: 77 -> 96. The full suite also
  passes with the oldest allowed dependencies (NumPy 1.22.0,
  SciPy 1.8.0) on Python 3.9 and 3.10.

## 0.11.1 (2026-09-22)

Two silent failures fixed, the README rewritten, and CI extended.

### Fixed

- `fit_map` caught every per-pixel `ValueError`, so a mistake in its
  own settings -- an unknown `baseline` name (e.g. `"Linear"`),
  reversed or overlapping windows, or a window with too few points --
  masked every pixel and returned an all-NaN result with no error.
  These settings are now checked once, before any pixel is fitted,
  with the same messages as `fit_two_modes` (the checks now live in
  one shared helper used by both). Valid settings give unchanged
  results.
- `fit_map` now also refuses a wavenumber axis containing NaN or
  infinity. Before, spectral points with a NaN wavenumber were
  silently left out of every pixel's fit (the fit itself still ran).
  `fit_two_modes` on its own is unchanged in this respect.
- `bayesian_map_inversion` did not check the rank of the lever-arm
  matrix. A rank-deficient `K` makes its sparse system singular: it
  returned NaN maps at `lam = 0` (with a SciPy warning) and arbitrary
  finite maps at `lam > 0` (no warning). It now refuses, with the same
  message as `MultiModeModel`, and also refuses a non-finite `K`.

### Tests

- New `tests/test_refusals_v0111.py` (4 tests): the `fit_map`
  refusals, pixelwise equality with `fit_two_modes` for valid
  settings, and the rank refusal of `bayesian_map_inversion`. Three of
  them fail on 0.11.0. Test count: 73 -> 77.
- The full suite passes with the oldest allowed dependencies
  (NumPy 1.22.0, SciPy 1.8.0) on Python 3.9 and 3.10.

### Changed

- CI: Python 3.10 added to the matrix (it now covers 3.9 to 3.14), and
  a new `oldest-dependencies` job runs the suite on Python 3.9 with
  NumPy 1.22.0 and SciPy 1.8.0.
- README rewritten for readers outside the field: a guide to the words
  used, eleven examples each with its real printed output, a list of
  every exported name, the refusals, and the actual tolerance of each
  test check.
- `calibration` module docstring: "QR solve" corrected (see below).
- `bayesian` docstrings referred to a `MultiModeSeparation` class that
  does not exist; they now name `MultiModeModel`.
- CONTRIBUTING.md: dependencies are NumPy and SciPy (it said NumPy
  only).

### Corrections to earlier notes

- The 0.11.0 README said the tests run on Python 3.9-3.14; the CI
  matrix did not include 3.10 (the 0.6.0 note lists the matrix
  correctly). It also described every test as "pinned to an exact
  result" at "machine precision", and said the tests reproduce the
  published separations of all three cited sets; many checks use
  stated tolerances (1e-8 to 1e-12 for the noise-free inversion round
  trips, 1e-4 and 1e-3 for the noiseless map-fit round trip, 5e-3 for
  the two-peak spectrum round trip, wider for statistical checks), and
  only `mos2_a1_2la` is checked against published separations.
- The 0.7.0 note (and, until now, the `calibration` module
  docstring) call the cross-check "an independent QR solve"; the test
  uses `numpy.linalg.lstsq` on the whitened system, which is not a QR
  solve. The docstring now says so.
- The 0.11.0 README attributed the E' + A'1 pair itself to Michail
  et al., ACS Appl. Mater. Interfaces 16, 49602 (2024). As the
  `mos2_eprime_a1` docstring states, that paper supplies the biaxial
  Grueneisen parameters; the pair's historical use is cited to
  Michail et al., Appl. Phys. Lett. 108, 173102 (2016). The README
  now attributes each number as the docstring does.
- The 0.9.0 "machine-precision noise-free round trip" of
  `ThreeCauseModel` is asserted to 1e-9 (1e-8 for temperature).

## 0.11.0 (2026-09-18)

The calibration's own uncertainty carried into the maps, and a
future-proofing pass.

- `propagate.separation_with_calibration`: two-mode inversion that
  also propagates the lever-arm calibration covariance into the
  strain and density error bars, reporting the shift-noise and
  calibration contributions separately. Built on the exact
  derivative identity dx/dK_mj = -K^-1 E_mj x of the two-mode
  inverse; the multimode case is deliberately not half-shipped.
- README documents the verified 2024-2026 sources for W-based
  materials (WSe2/WS2 strain and temperature responses) and states
  plainly why no W-material doping arm ships as a constant: the
  measured doping behavior has no clean linear coefficient yet, and
  this package does not ship half a lever-arm matrix.
- CI now also runs on Python 3.14.
- Anchors: zero calibration covariance reduces exactly to the plain
  inversion; the derivative identity checked against finite
  differences of the actual re-solve; 400 seeded Monte-Carlo lever-
  arm draws match the reported calibration part; the quadrature
  split exact; multimode calibrations refused by the two-mode tool.

## 0.10.0 (2026-09-17)

Lab adaptability: the calibration planned before it is measured.

- `lab.plan_calibration`: the exact covariance `calibrate_lever_arms`
  will report, computed from the reference design alone -- the model
  is linear, so this is the same (X^T W X)^-1 matrix, not an
  approximation. Collinear designs are reported non-identifiable by
  the same rank argument on which the calibration refuses.
- `lab.design_references`: greedy D-optimal choice of which reachable
  (strain, density) states to prepare (Pukelsheim, Optimal Design of
  Experiments, SIAM (2006)).
- `lab.repeats_for_sigma`: the repeat count for a target lever-arm
  uncertainty, in closed form -- r copies of a design scale its
  covariance by exactly 1/r.
- Anchors: planned covariance equals the calibration's to machine
  precision; the orthogonal unit design's exact identity covariance
  is predicted in advance; the 1/r scaling asserted by tiling the
  design; the greedy design contains the off-line point any
  identifiable subset needs and never loses to a random subset;
  collinear refusals mirrored across all three tools.

## 0.9.0 (2026-09-13)

Physics upgrade: temperature as a third separable cause, and as a
direct Bose-factor measurement.

### Added

- `ThreeCauseModel` / `ThreeCauseResult`: the weighted-least-squares
  separation extended to strain, carrier density AND temperature,
  from m >= 3 modes and your calibrated temperature coefficients
  d(omega)/dT (cited, user-supplied -- material-, mode-, thickness-
  and substrate-specific, so none are shipped; for monolayer MoS2
  see e.g. Sahoo et al., J. Phys. Chem. C 117, 9042 (2013)). Full
  per-pixel 3x3 covariance, chi-square map against dof = m - 3, and
  a rank-3 identifiability refusal. Anchors: machine-precision
  noise-free round trip; per-pixel agreement with an independent
  whitened `lstsq` path; covariance equal to the direct textbook
  inverse; exact consistency with the existing two-cause solver when
  a known temperature's shift is subtracted first.
- `temperature_from_anti_stokes` / `anti_stokes_ratio` /
  `calibrate_anti_stokes`: the anti-Stokes/Stokes Raman thermometer,
  I_AS/I_S = C exp(-hbar omega / kB T), with the prefactor C
  calibrated at one known temperature rather than assumed 1 (the
  standard-practice correction for cross-section and spectrometer
  response), exact closed-form inversion, optional exact error
  propagation, and a refusal when ratio >= C (no finite positive
  temperature exists; the calibration or background is wrong).
  Anchors: machine-precision round trip; the second radiation
  constant hc/kB computed from the exact SI defining constants and
  asserted against SciPy's CODATA table (two independent sources);
  analytic error propagation against a central finite difference;
  monotonicity; refusal tests.

## 0.8.0 (2026-09-12)

From-the-instrument release: the path from a measured hyperspectral
map to the strain and charge maps is now covered end to end, with
honest per-pixel failure reporting.

### Added

- `fit_map` / `MapFitResult`: the two-mode peak fit at every pixel of
  an (H, W, L) cube, returning the four shift/uncertainty maps
  `SeparationModel.invert` consumes. Honest masking instead of silent
  garbage: non-finite counts, non-convergence, or a fitted center
  escaping its window mask the pixel NaN and flag it in `ok`; masked
  pixels propagate through the per-pixel inversion without touching
  neighbors. Anchors: pixelwise equality with direct `fit_two_modes`
  calls; a synthetic-cube round trip back to the generating strain
  and density maps; a corrupted pixel masked while its neighbors are
  bit-identical to the clean run.
- `load_spectrum_csv` / `save_spectrum_csv` and `load_map_csv` /
  `save_map_csv`: documented plain-text contracts
  (`wavenumber_cm1,counts`; maps add 0-based `row,col` on a complete
  grid with one shared, strictly increasing wavenumber axis), exact
  round trips, and refusals with explanations for wrong headers,
  grid holes, and per-pixel axes.
- `baseline="linear"` on `fit_lorentzian` and `fit_two_modes`: a
  linear-baseline term for spectra on a sloped fluorescence
  background, with the analytic Jacobian extended. The tests
  demonstrate the constant-baseline center bias on a sloped
  background (beyond 3 sigma) and its recovery (to 1e-6) -- and that
  the historical constant-baseline path is unchanged. `PeakFit`
  gains `slope` / `slope_sigma`.

### Changed

- `bayesian_map_inversion` refuses non-finite shift maps with an
  explanation (the smoothness prior couples pixels, so masked pixels
  must be excluded or infilled deliberately), instead of solving
  around them silently.
- README rewritten: organized by workflow rather than by release
  history, in plainer language, same facts.

## 0.7.0 (2026-09-10)

### Added

- `calibrate_lever_arms` / `CalibrationResult`: fit the (m, 2)
  lever-arm matrix from the user's own reference measurements (known
  strain and density states, measured shifts) by weighted least
  squares -- exact known-noise covariances when sigmas are given,
  residual-variance estimates otherwise (refusing n < 3 in that
  case), per-mode chi-square consistency check, and an
  identifiability refusal for collinear reference states.
  `CalibrationResult.coefficients()` packages a two-mode calibration
  as a `ModeCoefficients` with a mandatory provenance string; `.K`
  feeds `MultiModeModel` for m > 2.
- Anchors: exact noise-free recovery; agreement with an independent
  QR solve to 1e-10; identity covariance on the orthogonal unit
  design; Monte-Carlo scatter matching reported sigmas;
  calibrate-then-invert round trip through `SeparationModel`.

## 0.6.0 (2026-09-05)

The v0.6 roadmap item -- joint Bayesian inversion with spatial priors
-- plus the Voigt fitter previously documented as out of scope. The
roadmap is now complete.

### Added

- `bayesian_map_inversion`: joint MAP inversion of whole shift maps
  with a Gaussian Markov random field smoothness prior (Rue and Held
  2005) on the strain and density fields, independently weighted
  (`lam_strain`, `lam_density`), solved exactly as one sparse linear
  system on the 4-neighbor pixel lattice with Neumann boundaries.
  Exact per-pixel posterior sigmas on request (`posterior_sigma=True`;
  the dense inverse is refused above `max_dense` unknowns rather than
  approximated silently). Anchors asserted in the tests, not stated:
  `lam = 0` reproduces `MultiModeModel.invert`'s maps and sigmas to
  machine precision; a spatially constant noiseless truth is recovered
  exactly at every `lam` (the prior vanishes on constants); the
  `lam -> infinity` limit is the independently computed pooled
  precision-weighted GLS; posterior sigmas shrink monotonically with
  `lam` (Loewner order).
- `fit_voigt` / `voigt` / `VoigtFit`: Voigt lineshape via the Faddeeva
  function `scipy.special.wofz`, peak-height normalized, fitted by the
  same Levenberg-Marquardt loop as `fit_lorentzian` with the analytic
  Jacobian from w'(z) = 2i/sqrt(pi) - 2 z w(z). Anchors: gamma = 0 is
  the Gaussian exactly (identity of the Faddeeva function, < 1e-14
  pointwise); sigma -> 0 converges linearly to the Lorentzian; the
  analytic Jacobian matches finite differences; noiseless lines are
  recovered to 1e-8 from automatic starting values.

### Changed

- README: roadmap marked complete, with the deliberate-scope
  statement (no invented hyperparameter inference, no uncited
  coefficient values, the stated prior graph rather than a kernel
  zoo); fitter section covers both lineshapes.
- `fitting` module docstring no longer claims NumPy-only dependencies
  (scipy has been a declared dependency since the finite-well test
  references) nor that Voigt is out of scope.
- CI matrix: Python 3.9, 3.11, 3.12, 3.13.

## 0.5.0 (2026-08-29)

- Overdetermined multimode GLS inversion (`MultiModeModel`) with
  per-pixel chi-square model checking and `compare_mode_sets`.

## 0.4.0

- Peak-fitting front end: `fit_lorentzian`, `fit_two_modes`.

## 0.3.0

- Graphene G + 2D coefficient set (Lee et al. 2012).

## 0.2.0

- Documented example coefficient sets with citations.

## 0.1.0

- Initial release: two-mode linear inversion with uncertainty
  propagation and conditioning diagnostics.
