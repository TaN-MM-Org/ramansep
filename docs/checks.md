# How the results are checked

182 automated tests run on every push and pull request, on Python 3.9,
3.10, 3.11, 3.12, 3.13 and 3.14, and once more on Python 3.9 with the
oldest NumPy (1.22.0) and SciPy (1.8.0) the package allows. The
numerical checks compare the package with an independent calculation,
a closed form, a published number, or a simulation with fixed random
seeds; the others check that refusals fire. The main checks, with the
tolerance each test really uses. "To 1e-12" means the difference may be
at most 1e-12; "plus a relative 1e-5" means that 1e-5 times the size
of the expected value is also allowed. Where a test does not set both
parts, NumPy's own defaults apply, and these are listed too:

**Two-mode inversion and the cited sets**

- Forward-then-invert round trips recover strain and density to
  1e-12 plus a relative 1e-7 (synthetic set, both MoS2 sets) and to
  1e-12 plus a relative 1e-5 (graphene set).
- Reported error bars match the scatter of 200 000 seeded noisy
  inversions to within 2 %.
- MoS2 A'1 + 2LA(M), paper edge spot: zero strain to 1e-12, density
  0.5/2.2 x 1e13 cm^-2 to a relative 1e-12, within 0.5e11 of the
  paper's 2.3e12 cm^-2. Interior spot: strain 0.134 % within 0.0005,
  density below 7.6e11 cm^-2 in size.
- The E' + A'1 strain arms equal -2 gamma omega / 100 from the cited
  Grueneisen parameters within 0.005; its strain error bar is more
  than 4 times that of the A'1 + 2LA(M) pair.
- Graphene: pure-strain and pure-doping trajectories decompose to zero
  doping and zero strain to 1e-12; the noise amplification equals its
  closed form to a relative 1e-12 plus 1e-8.

**Peak fitting and maps**

- Analytic derivatives match finite differences (Lorentzian: 1e-7
  plus a relative 1e-5; Voigt: 1e-6).
- A noiseless Lorentzian is recovered from automatic starting values
  (center and width to 1e-8, height and offset to 1e-6); a noiseless
  Voigt to 1e-8.
- On 40 seeded noisy spectra, (center error / reported sigma) has a
  standard deviation between 0.5 and 2.0 and a mean below 0.6 in size.
- The Voigt with zero Lorentzian width equals the Gaussian to 1e-14;
  as the Gaussian width shrinks tenfold (1e-3 to 1e-4), the gap to
  the Lorentzian shrinks by a factor of more than 9 (and is below 1e-5
  at width 1e-3).
- A sloped background biases a constant-baseline center by more than
  3 of its sigmas; the linear baseline recovers the center to 1e-6.
- `fit_map` gives the `fit_two_modes` result at the pixel checked
  (shifts to 1e-4 of their error bar, error bars to a relative 1e-5;
  exactly equal before 0.15.0, see "New in 0.15.0" below); on a
  noiseless synthetic cube the maps invert back to the truth (strain
  to 1e-4, density to 1e-3); a dead pixel is masked and the other
  pixels' shifts agree with the clean run to 1e-4 of their error bar;
  with noise, every strain error is below 5 error bars + 1e-3.
- The CSV save/load round trips are exact (bit-identical arrays).
- Configuration errors in `fit_map` (unknown `baseline` name,
  reversed or overlapping windows, too few points in a window, a NaN
  in the wavenumber axis) are refused, and valid settings still give
  the `fit_two_modes` result (new in 0.11.1; to the tolerances above
  since 0.15.0).

**Multimode and map inversion**

- With two modes, `MultiModeModel` equals `SeparationModel` (maps to
  1e-12 plus a relative 1e-5, error bars to a relative 1e-12 plus
  1e-8).
- On 1600 seeded pixels the mean chi-square is within 0.1 of its
  degrees of freedom and the mean p-value within 0.05 of 0.5; a hidden
  extra shift gives median p-values below 1e-6, against above 0.1
  elsewhere.
- `bayesian_map_inversion` at `lam = 0` equals the per-pixel result
  (maps to 1e-12, error bars to 1e-13); a constant noiseless truth is
  recovered to 1e-12 at every `lam` tried (0, 1, 250); at `lam = 1e9`
  it matches an independently computed pooled estimate to 1e-5; error
  bars never grow as `lam` increases (checked at `lam` = 0, 0.5, 2
  and 10). A rank-deficient matrix is refused at `lam` = 0 and 1 (new
  in 0.11.1).

**Calibration and planning**

- Noise-free calibration recovers the lever arms to 1e-12, and agrees
  with an independent `numpy.linalg.lstsq` solve to 1e-10.
- Over 400 seeded calibrations the scatter of the fitted arms matches
  the reported error bars within 15 %.
- The planned covariance equals the one the calibration reports to
  1e-15; repeating a design 7 times divides it by 7 to a relative
  1e-12; on a test set of candidates where only one is off the line,
  the greedy design includes it, and it is never worse than any of 30
  random subsets of the same size.
- `separation_with_calibration`: with zero calibration covariance it
  equals the plain inversion to 1e-12 plus a relative 1e-5; its
  calibration part matches
  400 seeded lever-arm draws within 20 %; the derivative identity it
  uses matches finite differences to a relative 1e-5 plus 1e-10.

**Temperature**

- `ThreeCauseModel` recovers noise-free strain and density to 1e-9
  and temperature to 1e-8, agrees with an independent per-pixel
  least-squares solve to the same tolerances, and with a known
  temperature subtracted matches the two-cause solver to 1e-10.
- hc/kB agrees with SciPy's CODATA table to a relative 1e-9.
- The anti-Stokes thermometer round trip holds to a relative 1e-9,
  the calibration constant to 1e-12, and the error propagation matches
  a finite difference to a relative 1e-5.
- With a NaN shift at one pixel and a NaN error bar at another,
  `ThreeCauseModel` returns NaN at exactly those two pixels and, at
  every other pixel, the results of the run without them (new in
  0.12.0; to a relative 1e-9 since 0.15.0, set from the condition
  number 1.3e5 of the systems).

**New in 0.12.0** (`tests/test_v012.py`, 19 tests)

- Joint two-peak fit: its exact derivatives match central finite
  differences to 1e-6 of each derivative's largest value (plus 1e-9),
  with both baselines. On a noiseless pair 19 cm^-1 apart (widths 5
  and 6 cm^-1) the separate-window fits are off by more than 0.05 and
  0.02 cm^-1; the joint fit recovers both centers and widths to 1e-8
  cm^-1 and heights and offset to 1e-6, also on a sloped background
  (slope to 1e-8) and with the windows given in reverse order. On 600
  seeded noisy spectra of a pair 12 cm^-1 apart, the scatter of each
  fitted center is within 12 % of the reported error bar, the mean
  error is below 4 of its standard errors, and the measured
  correlation of the two centers is within 0.12 of the reported one
  (which is above 0.05). `fit_map(..., joint=True)` equals
  `fit_two_modes(..., joint=True)` at every pixel checked (to the
  tolerances of `fit_map` above since 0.15.0).
- `fit_map` checks: on 30 seeded peak-free spectra, without `min_snr`
  at least one pixel is kept and at least one is masked for a negative
  height; with `min_snr=3` none is kept. All 10 seeded spectra with
  real (weak) peaks are kept, with shifts and error bars bit-identical
  to the run without the checks. Constructed spectra produce the
  reason codes 0, 1, 5 and 7.
- `bayesian_map_inversion`: with per-pixel error bars and `lam = 0`
  it equals `MultiModeModel` given the same error bars (maps to 1e-12,
  error bars to 1e-13); per-pixel error bars that are constant per
  mode equal the scalar path (maps to 1e-12, error bars to 1e-13).
  With a pixel without data, a missing mode at another pixel and a
  missing error bar at a third, `fill_masked=True` agrees with an
  independent dense least-squares solve of the same objective
  (`numpy.linalg.lstsq`) to 1e-10. A filled pixel equals the average
  of its neighbors to 1e-12 (interior and corner pixel), with a larger
  error bar than its measured neighbors; a constant truth is recovered
  through a 2 x 3 hole to 1e-12 at `lam` = 0.5 and 250.
- `multimode_with_calibration`: with a two-mode calibration it equals
  `separation_with_calibration` (all values and error bars, relative
  1e-10 plus 1e-13); its derivative formula matches central finite
  differences of the `MultiModeModel` re-solve to a relative 1e-6 plus
  1e-10 at a point with a non-zero residual; its calibration part
  matches 400 seeded lever-arm draws within 20 %; with zero
  calibration covariance it gives the `MultiModeModel` error bar to a
  relative 1e-12; masked pixels stay NaN.
- New refusals fire: non-finite lever arms (`SeparationModel`,
  `MultiModeModel`, `compare_mode_sets`), a negative shift error in
  `SeparationModel` (NaN still passes as a masked pixel), a zero,
  negative, NaN or infinite sigma and a `K` that is not (m, 2) in
  `compare_mode_sets`.

**New in 0.13.0** (`tests/test_v013.py`, 18 tests)

- Each fix below has a test that fails on 0.12.0 and passes now.
- Text tables: files are written line by line from arrays built
  independently in the test (a serpentine scan with the wavenumber
  running high to low; a comma-separated file with a text header and
  the columns in another order). `load_map_table` returns those arrays
  exactly (bit for bit), and `fit_map` on the loaded cube equals
  `fit_map` on the original cube bit for bit. Each refusal fires.
  `load_spectrum_table` reverses a descending export exactly.
- `calibrate_lever_arms(..., fit_offset=True)`: noise-free arms and
  offsets are recovered to 1e-12. With per-point error bars, the arms
  and offsets agree with an independent `numpy.linalg.lstsq` solve to
  1e-10, and the covariance agrees to a relative 1e-10 with the closed
  form of the Frisch-Waugh-Lovell theorem (arms from the
  weighted-centered design; offset variance 1/sum(w) plus the
  propagated mean state). Without error bars the covariance equals the
  residual-variance formula with n - 3 degrees of freedom (relative
  1e-9). The through-origin fit of offset data is off by exactly the
  closed-form projection of the offsets (to 1e-12), more than 1 cm^-1
  per percent here; the offset fit removes it. Over 400 seeded
  calibrations the scatter of the arms and offsets matches the
  reported error bars within 15 %, and the mean chi-square is within
  0.4 of its 4 degrees of freedom. The calibration part of
  `separation_with_calibration` matches 400 seeded offset calibrations
  within 20 %. `plan_calibration(..., fit_offset=True)` equals the
  reported covariance to 1e-15, and repeating the design r times
  divides it by r (relative 1e-12).

**New in 0.14.0** (`tests/test_v014.py`, 22 tests)

- Each fix below has a test that fails on 0.13.1 and passes now.
  Calibration with the density in cm^-2 gives the same lever arms as
  in 1e13 cm^-2, rescaled (relative 1e-10, with and without the
  offset fit); planning gives the same error bars (relative 1e-10)
  and `design_references` picks the same states; a truly collinear
  design is still refused. `bayesian_map_inversion(...,
  fill_masked=True)` with the density in cm^-2 agrees with the run in
  1e13 cm^-2 to a relative 1e-5 (3e-7 in fact: a sparse solve with
  columns 1e13 apart in scale loses some digits).
- `fit_map` equals the per-pixel loop over `fit_two_modes` of 0.13.1
  (kept in the test as the reference): all four maps, `ok` and the
  reason codes, on a noisy map with peak-free pixels and a broken
  pixel, with both baselines, with and without `joint=True`, `min_snr`
  and `fwhm_range`. The result does not depend on how many pixels are
  fitted together, and a spectrum that `fit_lorentzian` refuses is
  masked with reason 2, as before. (Since 0.15.0 this is checked to
  stated tolerances, and not on the peak-free pixels; see "New in
  0.15.0".)
- `shift_correlation`: the error bars and the correlation equal
  K^-1 S K^-T computed independently with the full shift covariance S
  (relative 1e-12); zero correlation gives the old result bit for bit.
  On 400 seeded noisy repeats of two overlapping peaks fitted jointly,
  the measured correlation of the two shifts is within 0.12 of the
  reported one (about 0.4), and the spread of the inverted density is
  within 12 % of the error bar with the correlation, while the error
  bar without it is more than 15 % too large.
- `noise="varying"`: on 600 seeded shot-noise (Poisson) spectra of one
  peak, the scatter of the fitted center is between 1.5 and 1.9 times
  the default error bar and within 10 % of the `"varying"` one, with
  identical fitted values. On 600-pixel maps of two overlapping peaks
  fitted jointly, the same holds for both shifts (default more than
  1.25 times too small); with noise of the same size everywhere both
  settings are within 10 % of the scatter. The error bars equal the
  sandwich formula built from an independent finite-difference
  Jacobian (relative 1e-5), and `fit_map` equals `fit_two_modes` with
  this setting too (to the tolerances of `fit_map` above since 0.15.0).
- `region_mean`: the mean equals the mean of the per-pixel
  `SeparationModel.invert` maps (1e-14); the shift part equals the sum
  of the per-pixel covariances over N^2 (relative 1e-12); the
  reference part equals the error bar of one pixel with shift errors
  (u1, u2) (relative 1e-12); the calibration part equals that of
  `separation_with_calibration` at the mean shifts (relative 1e-10),
  and the derivative behind it matches finite differences (relative
  1e-6). The homogeneity chi-square equals an independent computation
  in (strain, density) space (relative 1e-9); over 400 seeded uniform
  regions its mean is within 3 standard errors of the degrees of
  freedom and the share of p-values below 0.05 is within 0.035 of
  0.05; a region with a real gradient gives p below 1e-6.
- `region_contrast`: equals the difference of the two means (1e-13);
  the shift parts add in quadrature (relative 1e-12); a common offset
  added to all shifts leaves the contrast unchanged (1e-12) while each
  mean moves by K^-1 times it; the calibration part equals that of
  `separation_with_calibration` at the difference of the mean shifts
  (relative 1e-10).
- Over 400 seeded trials that repeat the calibration measurement and
  fit, the map noise and the reference error, the spread of the region
  mean and of the contrast is within 12 % of the reported total error
  bars, the contrast is unbiased (within 4 standard errors) and its
  density error bar is less than half that of the mean.
- Both tutorials run and print exactly the output shown above and at
  the top of each script.
- Refusals fire for each case listed under
  [When it refuses](limits.md#when-it-refuses-and-why) that is new in 0.14.0.

**New in 0.15.0** (`tests/test_v015.py`, 11 tests, and changed tests)

- Each fix below has a test that fails on 0.14.0 and passes now.
  `bayesian_map_inversion` with the density in cm^-2, in m^-2 or in
  units of 1e19 cm^-2 instead of 1e13 cm^-2 (the density column of K
  divided by 1e13 or 1e17, or multiplied by 1e6) gives the maps and
  error bars of an independent dense solve of the well-scaled
  problem to 100 eps cond(A) relative (7.6e-13 for the test map;
  0.14.0 was off by 6.1e-4 in cm^-2, refused m^-2 and was off by 8e-13
  in units of 1e19 cm^-2). Matrices whose columns are within 2^10 in scale take the
  0.14.0 code path, and equal the dense solve to the same tolerance.
  `MultiModeModel`, `ThreeCauseModel`, `compare_mode_sets` and
  `bayesian_map_inversion` accept a density in m^-2 and give the
  results in 1e13 cm^-2, rescaled (relative 1e-10, and 1e-8 for the
  three-cause model, whose systems have a condition number of 3.1e6 in
  mixed units); a truly rank-deficient matrix is still refused
  in any unit.
- Posterior sigmas: the new computations equal the 0.14.0 dense
  inverse, built independently in the test, to 100 eps cond(A)
  relative, on maps with one row, one column, unequal smoothing
  weights, `lam = 0` and a nearly collinear K (one error bar per mode),
  and with per-pixel error bars and a missing value (sparse
  factorization; also on random sparse matrices, with block sizes that
  do not divide the size).
- `region_profile`: each bin equals the mean of the per-pixel
  `SeparationModel.invert` maps over its pixels (1e-14), its shift
  covariance the sum of the per-pixel covariances over N^2 (relative
  1e-12), and its error parts and homogeneity check those of
  `region_mean` on that bin (relative 1e-12). The calibration
  covariance between all pairs of bins equals the one built from a
  finite-difference Jacobian of an independent re-solve with perturbed
  lever arms (relative 1e-6); the reference covariance is
  K^-1 diag(u1^2, u2^2) K^-T for every pair (relative 1e-12), and an
  offset added to all shifts of one mode moves every bin by K^-1 times
  it. A combination with random weights equals c^T C c from the stored
  covariance (relative 1e-10). The integrated excess equals the sum
  by hand (relative 1e-13); its reference part is zero to 1e-12 of a
  bin's; its shift part equals a pixel-level linear form (relative
  1e-10) and its calibration part finite differences of a re-solve
  (relative 1e-6). `contrast(i, j)` equals `region_contrast` on the
  two bins' pixels (relative 1e-12).
- Over 300 seeded trials that repeat the calibration measurement and
  fit, the map noise and the reference error, the spread of the
  integrated excess and of a bin mean is within 15 % of the reported
  error bars (measured: 3 % and 4 %), the excess is unbiased (within 4
  standard errors), and the measured correlation of two bins' density
  errors is within 0.1 of the reported one (0.988 against 0.987).
- The third tutorial runs and prints exactly the output shown above
  and at the top of the script.
- Refusals fire for each case listed under
  [When it refuses](limits.md#when-it-refuses-and-why) that is new in 0.15.0.
- Changed tests: the comparisons of the stacked `fit_map` with the
  single-spectrum fits (and of `ThreeCauseModel` runs on stacks of
  different length) demanded exact equality. They passed on the
  machine of 0.14.0, but the stacked and the single matrix products
  are different NumPy/BLAS calls, which another CPU may round
  differently in the last digit. They now use tolerances derived from
  the stopping rule of the fit: a converged fit stops once a step
  lowers the cost by less than a relative 1e-12, so a stop one step
  earlier or later moves a parameter by at most about
  1e-6 sqrt(n - p) of its error bar (n points, p parameters); shifts
  are compared to 1e-4 of their error bar, error bars to a relative
  1e-5. Pixels without a peak are no longer compared: a fit to pure
  noise can run away (to centers of 1e20 to 1e76 cm^-1), and changing
  the counts of the test map by one unit in the last place already
  flips the mask reason of 1 or 2 of its 18 peak-free pixels between
  3 ("did not converge") and 4 ("center outside its window"). In 15
  such trials on that map (with `min_snr=2`) these pixels stayed
  masked every time; only the reason code changed.

**New in 0.16.0** (`tests/test_v016.py`, 14 tests, and one changed test)

- Each fix below has a test that fails on 0.15.2 and passes now. With
  an infinite sigma on one of four modes, the chi-square and the
  p-value equal those of the model without that mode (chi-square to a
  relative 1e-12, p to 1e-10), and the other pixels of the map are
  unchanged (relative 1e-12); with three modes and one infinite sigma,
  the check is NaN. With one usable mode left, all of 2000 random
  lever-arm matrices are refused. A `mode_names` list of the wrong
  length and a fractional `n_pick` are refused.
- Correlated shift errors: with two modes, `MultiModeModel` equals
  `SeparationModel` with the same correlation (maps to a relative
  1e-12 plus 1e-14, error bars and correlation to a relative 1e-10), and the covariance
  equals K^-1 S K^-T computed in the test (relative 1e-10). With five
  modes and a random correlation matrix and error bars per pixel, the
  estimate, its error bars, the chi-square and the p-value of
  `MultiModeModel` and `ThreeCauseModel` equal an independent solve,
  whitened with a Cholesky factor of the covariance and done with
  `numpy.linalg.lstsq` (relative 1e-9, plus 1e-12 for the estimates;
  p to a relative 1e-8). Zero correlations give the independent-error
  results (relative 1e-11 plus 1e-14 for `MultiModeModel` and
  `multimode_with_calibration`, relative 1e-9 plus 1e-12 for the
  three-cause model, whose systems have condition numbers of 3.5e5 to
  1.2e7).
  On 20000 seeded draws of correlated noise, the spread of strain and
  density is within 3 % of the reported error bars (measured: within
  1 %), the mean chi-square within 3 standard errors of 1, and the share
  of p-values below 0.05 within 0.005 of 0.05 (measured: 0.04965). The
  estimate that ignores the correlation has the larger variance
  (Gauss-Markov theorem; checked as a positive semidefinite
  difference), whose value from the sandwich formula matches its
  spread within 3 %, and only 1.1 % of its p-values fall below 0.05.
  A NaN in the correlation matrix or the sigmas of one pixel masks
  only that pixel; an infinite sigma gives the result of the model
  without that mode (relative 1e-10). The calibration part of
  `multimode_with_calibration` with correlations equals the one from a
  central finite-difference Jacobian of the re-solve (relative 1e-6),
  and with two modes it equals `separation_with_calibration`
  (relative 1e-10).
- `fit_voigt(..., noise="varying")`: the error bars equal the sandwich
  formula built from a central finite-difference Jacobian of `voigt`
  (relative 1e-5), and the fitted values are those of the default. On
  600 seeded shot-noise spectra of one Voigt peak, the spread of the
  fitted center is 1.6 times the default error bar (asserted: 1.5 to
  1.9) and within 2 % of the `"varying"` one (asserted: within 10 %).
- Changed test: `test_model_violation_is_flagged` ended in
  `assert ... or True`, which cannot fail. It now checks that the rows
  that later get the hidden shift are not flagged before it (smallest
  p-value above 1e-4, median above 0.1).

**New in 0.17.0** (`tests/test_v017.py`, 15 tests, and one changed test)

- Each fix below has a test that fails on 0.16.0 and passes now. A
  2 x 2 lever-arm matrix with proportional rows whose determinant
  rounds to 3.9e-17 is refused (0.16.0 gave a strain of 3.9e16); a
  matrix in very different units is still accepted and gives the same
  density, rescaled (relative 1e-12; measured 1.8e-16). On a 70 x 70
  map (9800 unknowns, above `max_dense`), the posterior sigmas of the
  lattice path equal entries of the inverse posterior precision
  computed one at a time with SciPy's sparse solver (relative 1e-10;
  measured 4.4e-16); 0.16.0 refused the map.
- Correlated errors in `bayesian_map_inversion`: at `lam = 0` it equals
  `MultiModeModel` with the same correlation, given as one matrix, one
  matrix per pixel or a dict (relative 1e-10; measured 6.5e-15). With
  `lam > 0`, per-pixel sigmas, per-pixel correlation matrices and
  missing values (one mode at one pixel, a whole pixel at another), its
  maps and posterior sigmas equal a dense least-squares solve built in
  the test, which whitens each pixel with a Cholesky factor of its
  shift covariance (relative 1e-9; measured 1.3e-13); also on the
  lattice path (measured 2.6e-14). The identity correlation gives the
  independent-error result (relative 1e-12; measured 1.9e-14), and a
  density in cm^-2 gives the same maps, rescaled (relative 1e-10;
  measured 1.1e-14).
- The evidence: differences of `bayesian_log_evidence` between two
  pairs of weights equal those of the dense Gaussian density of the
  shifts, N(s; 0, S + K Q^-1 K^T), computed in the covariance form with
  a proper prior Q + delta I and extrapolated to delta = 0 (to 2e-6;
  measured 9e-9 to 3.5e-7), without and with correlations and with
  missing values. The lattice and the sparse LU computations agree
  (measured 5.7e-14); adding a constant strain and density to the
  whole map leaves the evidence unchanged (measured 0); differences do
  not depend on the density unit. On 200 maps drawn from the prior
  with known weights, the mean score (derivative of the log evidence
  with respect to log lam) at the true weights is within 4 standard
  errors of zero (measured 1.8 and 1.5), and at four times the true
  weight it is 58 standard errors below zero; over 60 of them,
  `choose_smoothing` finds log lam without bias (measured 1.7 and 0.9
  standard errors). The chosen weights maximize the evidence (5 %
  steps either way lower it), a uniform truth is flagged at the upper
  end of the search, and the choice does not depend on the density
  unit (relative 1e-3; measured 3e-5).
- `ThreeCauseModel` with an infinite sigma equals the model without
  that mode (estimates, error bars, chi-square and p-value; relative
  1e-10, measured 0), also with correlations; the other pixels of a map
  do not change (bit for bit).
- `design_references(..., fit_offset=True)` on the candidates of
  example 7: for 3 to 6 picks its choice has the same lever-arm
  covariance determinant as the best subset of an exhaustive search
  (measured: identical), and the through-origin picks are 2.05 to 4.31
  times worse for the offset fit. A sweep along a line that misses the
  origin is refused with the offset and accepted without it.
- Decimal commas: a table written with decimal commas (tab- or
  semicolon-separated) loads to the same arrays as the same table with
  decimal points, bit for bit; without `decimal=","` it is refused.
- Changed test: `test_bayesian_refusals` checked that exact posterior
  sigmas of an 80 x 80 map are refused. Since 0.17.0 that refusal
  applies only where they need one sparse solve per unknown, so the
  test now asks for them with per-pixel sigmas.

**New in 0.18.0** (`tests/test_v018.py`, 5 tests)

- Joint Voigt fit: its exact derivatives match central finite
  differences to 1e-6 of the largest derivative, with both baselines.
  On a noiseless pair 19 cm^-1 apart it recovers both centers to
  1e-8 cm^-1, the widths to 1e-7, the heights to 1e-5 and the slope to
  1e-8, where separate Voigt window fits and a joint Lorentzian fit are
  each off by more than 0.01 cm^-1 (0.024 and 0.023 in example 22). On
  300 seeded noisy spectra of a pair 8 cm^-1 apart, the scatter of each
  fitted center is within 0.85 to 1.2 times the reported error bar,
  the mean error is below 4 of its standard errors, and the measured
  correlation of the centers is within 0.12 of the reported one
  (whose size is above 0.1). With shot noise (200 seeded spectra) the
  scatter is more than 1.2 times the `noise="constant"` error bar and
  within 0.85 to 1.2 times the `noise="varying"` one.

## Corrections in earlier versions

**0.17.0 fixed one silent failure and one needless refusal** (before
and after values from running 0.16.0 and 0.17.0 on the same input).

- `SeparationModel` refused a lever-arm matrix only when its
  determinant came out exactly zero. K = [[0.1, 0.3], [0.7, 2.1]] has
  proportional rows, but its determinant rounds to 3.9e-17, and shifts
  of 1 and 2 cm^-1 gave a strain of 3.9e16 with only a
  condition-number warning (`MultiModeModel` refused the same
  matrix). It now uses the same unit-free rank test as
  `MultiModeModel`.
- `bayesian_map_inversion(..., posterior_sigma=True)` refused maps
  above `max_dense` = 4096 unknowns even when the exact sigmas come
  from the eigenvectors of the pixel grid, which costs 7 ms for
  200 x 200 pixels. The limit now applies only where one sparse solve
  per unknown is needed. In the same case the maps are now also solved
  in those eigenvectors: 1.99 s became 0.009 s for 200 x 200 pixels,
  and the maps of the test inputs agree with 0.16.0 to a relative
  1.4e-13.

**0.16.0 fixed one misleading check and two silent argument errors**
(before and after values from running 0.15.2 and 0.16.0 on the same
input).

- `MultiModeModel.invert` with an infinite sigma (a mode that carries
  no information at a pixel) gave that mode zero weight, as it should,
  but still checked the pixel with m - 2 degrees of freedom. With four
  modes and one infinite sigma, a pixel whose fourth shift is off by
  0.5 cm^-1 got p = 1.26e-5 instead of 2.03e-6 (the p-value of the
  three-mode model); with three modes and one infinite sigma, no check
  is possible, but p was 1.0. The check now counts only the modes with
  a finite sigma, and gives NaN where none is left. A pixel with a
  single usable mode was refused only when the rounding of
  a11 a22 - a12^2 came out zero or negative: 669 of 2000 random
  lever-arm matrices gave finite values instead (for example strain
  -0.125 +/- 1.0e6). It is now always refused. Calls with finite
  sigmas give the same numbers as before, bit for bit.
- `compare_mode_sets` accepted a `mode_names` list longer than the
  number of modes and labeled the subsets with its first names, which
  is wrong whenever the list does not match the rows of `K`; a shorter
  list failed with an `IndexError`. Both are now refused.
- `design_references` cut a fractional `n_pick` down without saying so
  (2.7 picked 2 states). It is now refused.

**0.15.0 fixed two unit dependences, and corrected one documented
claim** (before and after values from running 0.14.0 and 0.15.0 on the
same input).

- `bayesian_map_inversion` gave maps that depended on the units of the
  lever arms. With the density in cm^-2 (lever arms near 1e-13 cm^-1
  per cm^-2) instead of 1e13 cm^-2, its sparse solve lost about four
  digits: on the test map the density differed from an independent
  dense solve by a relative 6.1e-4, and the strain by 1.4e-4 (less than
  the error bars, but a result should not depend on the unit). It now
  solves the same problem in a unit that differs by an exact power of
  two and scales the answer back: the difference is now about 1e-15.
  Lever arms whose columns are within a factor 2^10 in scale, such as
  the shipped sets and those of the README examples, take the code path
  of 0.14.0 and give the same maps; their posterior error bars, now
  computed faster, agree with 0.14.0 to a relative 1e-15.
- `MultiModeModel`, `ThreeCauseModel` and `bayesian_map_inversion`
  refused a lever-arm matrix with the density in m^-2 (the SI unit;
  arms near 1e-17 cm^-1 per m^-2) as "rank < 2" (or "rank < 3"), and
  `compare_mode_sets` returned an empty list for it. The rank is now
  judged on the matrix with unit-length columns, as `calibrate_lever_arms`
  has done since 0.14.0; the results equal those in 1e13 cm^-2,
  rescaled, to a relative 1e-14 (measured on the test inputs).
- The documentation said that `fit_map` gives "bit for bit" the
  numbers of the per-pixel loop over `fit_two_modes`, and the tests
  demanded that. It held on the machine where 0.14.0 was made, but it
  is not guaranteed on another CPU: the stacked and the single fits
  use different NumPy/BLAS calls. The text now says "up to rounding",
  and the tests use tolerances derived from the fit's stopping rule
  (see "New in 0.15.0" above). On pixels without a peak, a fit to pure
  noise can follow a chaotic path, so the reason code of such a masked
  pixel (3 or 4) can differ between machines.

**0.14.0 fixed two wrong refusals and one silent empty result, and
corrected one documented claim** (before and after values from running 0.13.1 and 0.14.0 on the
same input).

- `calibrate_lever_arms`, `plan_calibration` and `design_references`
  decided whether the reference states span the (strain, density)
  plane from the raw singular values of the design. That test depends
  on the units: with strain in percent and density in cm^-2 (values
  near 1e12 to 1e13), a well-spread set of six reference states was
  refused as "collinear" (`plan_calibration` returned
  `identifiable=False`). The test is now made on the design with each
  column scaled to unit length, which does not depend on the units.
  The same data now give the lever arms of the fit in 1e13 cm^-2,
  rescaled, to a relative 1e-10. Designs accepted before give the
  same numbers as before.
- `bayesian_map_inversion(..., fill_masked=True)` refused the same
  kind of input (a lever-arm matrix whose density column is 1e13
  times smaller) with "pooled information matrix is singular". The
  check now uses the unit-free form of that matrix.
- `compare_mode_sets` returned an empty list, without saying why, for
  a `subset_size` of 0, 1 or more than the number of modes. It now
  refuses such a value.
- The documentation said the peak-fit error bars are reliable when the
  residuals are dominated by uncorrelated noise. Shot noise is
  uncorrelated, yet with it the error bars are too small, because the
  noise is larger on the peak than on the background: by a factor of
  1.7 for the peak of example 18. The text now says that the default
  assumes the same noise level at every point, and `noise="varying"`
  gives error bars that hold for shot noise.

**0.13.0 fixed three silent failures** (before and after values from
running 0.12.0 and 0.13.0 on the same input).

- `load_spectrum_csv` returned a wavenumber axis containing NaN or
  infinity, although it promises to refuse an axis that is not
  strictly increasing: a file with the axis 400, nan, 402, 403 loaded
  as `[400, nan, 402, 403]`. It is now refused. (`load_map_csv`
  refused such an axis already, but with the message that pixel
  (0, 0) "carries a different wavenumber axis than pixel (0, 0)"; the
  message now says what is wrong.)
- `fit_map` with a NaN reference frequency reported every pixel as
  fitted (`ok` True at all pixels, `n_masked` 0) while every shift was
  NaN, and `fit_two_modes` returned a NaN shift. Both now refuse a
  reference that is not a finite number.
- `bayesian_map_inversion` with a NaN or infinite smoothness weight
  returned all-NaN maps with only SciPy's "Matrix is exactly singular"
  warning. It now refuses such a weight and suggests a large finite
  one for the fully pooled limit.

**Documentation corrections in 0.13.0.** The docstring of
`MultiModeResult` said that `condition_number` is that of the weighted
design matrix when the error bars are scalars; the code has always
returned the condition number of the unweighted lever-arm matrix (the
value is unchanged; the docstring now says so). The docstring of
`fit_voigt` said its default start splits the width evenly between the
Gaussian and Lorentzian parts; it starts with a Gaussian FWHM equal to
the estimated width and a Lorentzian FWHM of half of it. The
`fitting` module docstring said the tests recover amplitude and
baseline to 1e-8; they check 1e-6. `SeparationResult.density` was
documented as cm^-2 by default; it is in the unit of the lever arms
(1e13 cm^-2 for the MoS2 sets).

**0.12.0 fixed three silent or misleading behaviors.**

- `fit_map` kept pixels whose fitted "peak" had a negative height (a
  dip fitted to noise). Such pixels are now masked (reason code 5).
  Good pixels give the same numbers as before; on the map of example
  12, the off-flake pixels kept went from 6 of 20 to 3 of 20 (and to 0
  with `min_snr=3`).
- `ThreeCauseModel.invert` refused a whole map, with a misleading
  "singular" message, when one pixel carried a NaN error bar, which is
  how `fit_map` marks masked pixels. Such pixels now come out as NaN,
  as in `MultiModeModel`.
- `SeparationModel.invert` and `compare_mode_sets` accepted negative
  shift errors and squared the sign away (for example `sigma1=-0.1`,
  `sigma2=0.1` with `mos2_a1_2la()` gave a strain error bar of
  0.0048 %). Both now refuse them. `compare_mode_sets` also returned
  NaN variances, ranked first, for a zero or NaN sigma, and silently
  left out every subset with an infinite lever arm; it now refuses
  those inputs too.

**0.11.1 fixed two silent failures.**

- `fit_map` treated a mistake in its own settings (for example
  `baseline="Linear"`, or overlapping windows) like a bad pixel: it
  masked every pixel and returned an all-NaN result without an error.
  It now refuses such settings before fitting, as `fit_two_modes`
  does. Valid settings give the same results as before. `fit_map` now
  also refuses a wavenumber axis that contains NaN or infinity; before,
  spectral points with a NaN wavenumber were silently left out of the
  fits.
- `bayesian_map_inversion` did not check that the lever-arm matrix
  can separate the two causes. With a rank-deficient matrix it
  returned NaN maps (at `lam = 0`) or arbitrary finite maps (at
  `lam > 0`). It now refuses, as `MultiModeModel` does.

**0.8.0:** `bayesian_map_inversion` now refuses NaN shifts; before, it
solved around them silently.

**Documentation corrections in 0.11.1.** The README of 0.11.0 said the
tests ran on Python 3.9-3.14, but the CI matrix skipped 3.10 (added
now, with an oldest-dependencies job). It called every test "pinned to
an exact result" at "machine precision"; many use stated tolerances,
now listed above. It said the tests reproduce published separations
for all three cited sets; they do so for `mos2_a1_2la` only. The
calibration check described as "an independent QR solve" uses
`numpy.linalg.lstsq`. It cited the E' + A'1 pair itself to Michail et
al. (2024); that paper supplies the pair's Grueneisen parameters, and
the pair's historical use is Michail et al. (2016), as the docstring
says.

The full history is in [CHANGELOG.md](../CHANGELOG.md).
