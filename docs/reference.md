# What is in the package

Every name below is exported from `ramansep` (its `__all__`). Each
docstring (`help(ramansep.fit_map)`, for example) gives inputs, units
and conventions.

**Two-mode inversion**

- `SeparationModel(coefficients, condition_warn=30.0)`: inverts two
  shift maps (`invert(dw1, dw2, sigma1, sigma2, shift_correlation)`)
  into a `SeparationResult` with `strain`, `density`, `strain_sigma`,
  `density_sigma`, `correlation` and `condition_number`; `forward`
  predicts shifts. Error bars are computed only when both `sigma1` and
  `sigma2` are given. `shift_correlation` (new in 0.14.0) is the
  correlation of the two shift errors, as a joint fit reports it; the
  error bars then use the full 2 x 2 shift covariance (the GUM, JCGM
  100:2008, 5.2.2, Eq. (13)). Leaving it out treats the two errors as
  independent, as before.
- `ModeCoefficients`: the four lever arms of two modes plus the
  required `reference` string.

**Coefficient sets**

- `mos2_a1_2la()`, `mos2_eprime_a1()`, `graphene_g_2d_lee2012()`:
  the cited sets described in the next section.
- `synthetic_demo()`: arbitrary, non-physical values for tests and
  demos only.

**More modes, and whole maps**

- `MultiModeModel(K, mode_names)`, `MultiModeResult`: weighted
  least squares for any number (two or more) of modes, with `chi2_map`,
  `p_value` and `dof`. `invert(shifts, sigmas, shift_correlation=None)`:
  `shift_correlation` (new in 0.16.0) gives the correlations between
  the shift errors of different modes, as an (m, m) matrix, one matrix
  per pixel, or a dict `{(i, j): r}` of mode pairs (example 19). An
  infinite sigma leaves that mode out at that pixel, and since 0.16.0
  the model check there counts only the other modes.
- `compare_mode_sets(K, sigmas, mode_names, subset_size=2)`: ranks
  mode subsets by delivered variance (`subset_size` from 2 to the
  number of modes).
- `bayesian_map_inversion(K, shifts, sigmas, lam_strain, lam_density,
  posterior_sigma, max_dense, fill_masked, shift_correlation=None)`,
  `BayesianMapResult`:
  joint inversion of a whole map with a smoothness prior (a Gaussian Markov random
  field, Rue and Held 2005: a standard statistical way of saying that
  each pixel is probably close to its four neighbors). Since 0.15.0
  its answer does not depend on the units of the lever arms, and its
  exact error bars (`posterior_sigma=True`) are much faster (example 5).
  Since 0.17.0 it takes correlated shift errors (`shift_correlation`,
  example 21), and with one error bar per mode and no gaps it solves
  the map in the eigenvectors of the pixel grid, with exact error bars
  at any map size.
- `choose_smoothing(K, shifts, sigmas, separate=False, fill_masked,
  shift_correlation, search_range=1e6)`, `SmoothingChoice`,
  `bayesian_log_evidence(K, shifts, sigmas, lam_strain, lam_density,
  fill_masked, shift_correlation)` (new in 0.17.0): the smoothness
  weights that make the measured shifts most probable, and that
  probability (the evidence) for any weights (example 20).

**From spectra to shifts**

- `lorentzian`, `fit_lorentzian`, `PeakFit`: Lorentzian peak shape
  and a least-squares fit by the Levenberg-Marquardt method (a standard
  step-by-step curve-fitting method), using exact formulas for the
  derivatives; `baseline="constant"` or `"linear"`. Parameter errors
  are the standard linearized estimates. With the default
  `noise="constant"` they assume uncorrelated noise of the same size
  at every spectral point; `noise="varying"` (new in 0.14.0) drops the
  "same size" part, for shot-noise limited spectra (example 18).
- `voigt`, `fit_voigt`, `VoigtFit`: the Voigt shape, computed
  exactly with the Faddeeva function (a standard special function,
  `scipy.special.wofz`), normalized to peak height. `fit_voigt` takes
  `noise="varying"` since 0.16.0.
- `fit_two_modes(x, y, window1, window2, ref1, ref2, baseline,
  joint=False, noise="constant", profile="lorentzian")`: fits both
  peaks, each in its own non-overlapping window, or with `joint=True`
  both together (example 13), and returns `(dw1, dw2, sigma1, sigma2,
  fit1, fit2)`. `profile="voigt"` (new in 0.18.0) fits Voigt peaks,
  jointly too (example 22); the fits are then `VoigtFit`s, which carry
  `slope`, `slope_sigma` and `center_correlation` like `PeakFit`.
- `fit_map(..., joint=False, min_snr=None, fwhm_range=None,
  noise="constant")`, `MapFitResult`, `MASK_REASONS`: the same at
  every pixel of a cube, with masking of failed pixels and a per-pixel
  reason code (example 12). Since 0.14.0 it fits all pixels together,
  5 to 7 times faster on a 1200-pixel map (3 to 4 times with
  `joint=True`), with the same numbers as before up to rounding (on the
  machine of 0.14.0 they were identical; another CPU may differ in the
  last digits, see [How the results are checked](checks.md)), and returns
  `shift_correlation`, the correlation of the two shift errors at each
  pixel (0 for separate window fits, NaN where masked).
- `load_spectrum_csv`, `save_spectrum_csv`, `load_map_csv`,
  `save_map_csv`: the documented CSV formats of example 3.
- `load_spectrum_table(path, usecols, delimiter, decimal=".")`,
  `load_map_table(path, usecols, delimiter, decimals, decimal=".")`:
  plain text tables as instruments export them, with stage positions
  for maps (example 16, new in 0.13.0); `decimal=","` (new in 0.17.0)
  reads numbers written with a decimal comma.

**Calibration**

- `calibrate_lever_arms(strain, density, shifts, sigmas, mode_names,
  fit_offset=False)`, `CalibrationResult` (`K`, `K_sigma`, `cov`,
  `chi2`, `chi2_dof`, `n_points`, `condition_number`, `mode_names`,
  `coefficients(reference)` for two modes, and, with
  `fit_offset=True`, `offset`, `offset_sigma` and `full_cov`; example
  17, new in 0.13.0).
- `plan_calibration`, `design_references`, `repeats_for_sigma`:
  planning, example 7 (all three take `fit_offset=True`;
  `design_references` since 0.17.0).
- `separation_with_calibration`: example 8 (it takes
  `shift_correlation` too, since 0.14.0);
  `multimode_with_calibration`: the same for three or more modes,
  example 15 (it takes `shift_correlation` too, since 0.16.0).

**Regions of a map** (new in 0.14.0)

- `region_mean(coefficients, dw1, dw2, sigma1, sigma2, mask,
  shift_correlation=None, ref_sigma=None)`: the mean strain and
  density over a region, with the error split into three parts: shift
  noise (averages down over pixels), calibration (from a
  `CalibrationResult`; one lever-arm matrix serves every pixel, so it
  does not average down) and reference frequencies (`ref_sigma`, also
  common to all pixels). It also checks whether the pixels agree with
  one another within their error bars (`chi2`, `dof`, `p_value`) and
  gives their spread (`strain_scatter`, `density_scatter`).
- `region_contrast(coefficients, dw1, dw2, sigma1, sigma2, mask_a,
  mask_b, shift_correlation=None)`: region A minus region B, for
  example edge minus interior. The reference error cancels exactly, and
  the calibration part scales with the difference.
- `RegionEstimate`: the result of both. See the first
  [tutorial](tutorials.md).
- `region_profile(coefficients, dw1, dw2, sigma1, sigma2, coordinate,
  bins, mask=None, shift_correlation=None, ref_sigma=None)` (new in
  0.15.0): the mean strain and density in bins of a coordinate, for
  example the distance from an edge, each bin with the error budget of
  `region_mean`, plus the covariance between bins
  (`RegionProfile.covariance`, split into its three parts). The bins
  share the lever arms and the reference frequencies, so their errors
  are correlated, and a sum over bins needs that covariance.
  `RegionProfile.combination(strain_weights, density_weights)` gives
  any weighted sum of the bins with its error parts (a
  `LinearEstimate`); `integrated_excess(bulk, quantity="density",
  widths=None)` gives the sum over the other bins of width times
  (value minus the value of the `bulk` bin): across a straight edge,
  the excess per unit length of edge, in which the reference error
  cancels; `contrast(i, j)` gives bin i minus bin j as
  `region_contrast` would. See the third [tutorial](tutorials.md).

**Temperature**

- `ThreeCauseModel`, `ThreeCauseResult`: example 10;
  `invert(shifts, sigmas, shift_correlation=None)` takes the
  correlations as `MultiModeModel` does (new in 0.16.0). Since 0.17.0
  an infinite sigma leaves that mode out at that pixel, as in
  `MultiModeModel`.
- `anti_stokes_ratio`, `calibrate_anti_stokes`,
  `temperature_from_anti_stokes`, `HC_OVER_KB_CM_K` (hc/kB in cm K):
  example 9.

## Cited coefficient sets

Three sets ship with full provenance in their `reference` field and
docstring. Each docstring states which number comes from which source
and the conditions it applies under. Check that your sample matches
before use.

- `mos2_a1_2la()`: the A'1 + 2LA(M) pair for monolayer MoS2. Strain
  arms -5.1 and -20.9 cm^-1 per percent biaxial strain, computed by
  frozen-phonon DFT in the source paper (Mahim and Rahman, under
  review; data doi:10.5281/zenodo.21670315). A'1 doping response
  -2.2 cm^-1 per 1e13 cm^-2 of electrons, measured with a gate by
  Chakraborty et al., Phys. Rev. B 85, 161403(R) (2012). No
  measurement of the 2LA(M) doping response of MoS2 is known, so it is
  set to zero. In the source study, with its computed parameters, a
  response of up to half the frequency-scaled A'1 rate raises a
  recovered edge charge by 16%, and only a response above 3.7 times
  that rate reverses its sign. At the low end of the range the paper
  considers for the overtone's strain response, that threshold is 0.53
  times the rate; with all its stated input uncertainties, any response
  up to half the rate still gives an electron excess in 98% of its
  samples. The paper also notes that the computed strain arms are
  likely too large: on five monolayer WSe2 devices, a direct strain
  measurement (Michail et al., ACS Appl. Mater. Interfaces 16, 49602
  (2024)) gives an overtone-to-A'1 ratio of 1.8 where the calculation
  gives 4.8. Where 2LA(M) does not shift, the recovered strain is near
  zero for any non-zero overtone arm. Stated conditions: 1H monolayer
  (the common semiconducting crystal form), 532 nm laser, on an SiO2
  substrate, 300 K. The source paper itself applies the set outside
  these conditions, to tip-enhanced maps taken with 785 nm excitation
  on gold (Krayev et al.). The tests reproduce the source paper's
  separations from this set (example 1).
- `mos2_eprime_a1()`: the historically used all-optical E' + A'1 pair
  (Michail et al., Appl. Phys. Lett. 108, 173102 (2016)). Strain arms
  -4.31 (E') and -2.50 (A'1) cm^-1 per percent, from the measured
  biaxial Grueneisen parameters 0.56 and 0.31 of Michail et al., ACS
  Appl. Mater. Interfaces 16, 49602 (2024), converted with the mode
  frequencies 385.0 and 403.0 cm^-1. These are rounded monolayer
  values (see Mignuzzi et al., Phys. Rev. B 91, 195411 (2015)); Michail
  et al. 2016 place their strain-doping origin at 384.6 and
  402.7 cm^-1, which gives the same arms to the digits shown. Doping responses -0.33 (E') and
  -2.2 (A'1) cm^-1 per 1e13 cm^-2, measured by Chakraborty et al.
  (2012). Stated conditions: 1H monolayer, on SiO2, 300 K. Both modes
  respond weakly to strain, so it carries about five times the strain
  uncertainty (example 2): included for comparison.
- `graphene_g_2d_lee2012()`: the G + 2D decomposition of Lee et al.,
  Nat. Commun. 3, 1024 (2012). Its "doping" output is deliberately a
  G-band shift, not a density: graphene's doping response is
  nonlinear, so no universal linear rate exists to ship, and the
  docstring points to the gated calibrations needed for conversion.
  Stated for hole doping, uniaxial strain of random orientation.

**Tungsten-based materials (2024-2026).** For W-based monolayers the
literature now provides verified strain and temperature responses:
monolayer WSe2 biaxial strain rates (Michail et al., ACS Appl. Mater.
Interfaces 16, 49602 (2024)), monolayer WS2 strain rates (Roy, Yang
and Gao, Sci. Rep. 14, 3860 (2024)) and temperature coefficients
(Huang et al., Sci. Rep. 6, 32236 (2016)), while gate-calibrated
doping arms remain without a clean linear coefficient (the measured
behavior is an electron-only, threshold-like softening of the
out-of-plane modes, the vibrations in which atoms move perpendicular
to the sheet; Sohier et al., PRX 9, 031019 (2019)). That is why
no W-material set ships as constants here: the strain column is
citable, the doping column is not yet, and this package does not ship
half a lever-arm matrix. Calibrate your own with
`calibrate_lever_arms` (the doping arm from your own gated reference
points), and the provenance travels with the analysis.

For monolayer MoS2 temperature coefficients, the `thermal` module
docstring points to S. Sahoo et al., J. Phys. Chem. C 117, 9042
(2013); no temperature coefficient is shipped.
