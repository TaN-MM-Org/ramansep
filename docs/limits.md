# Limits, and when it refuses

## When it refuses, and why

`ramansep` raises `ValueError` instead of guessing when:

- a lever-arm matrix contains NaN or infinity; a two-mode lever-arm
  matrix is not 2 x 2 or is singular (the two modes respond
  identically; since 0.17.0 judged with the unit-free rank test of
  `MultiModeModel`, so a matrix that is singular up to rounding is
  refused too); a merely poorly conditioned one
  (condition number above `condition_warn`, default 30) gives a
  warning, not an error;
- a multimode or map lever-arm matrix has rank below 2 (below 3 for
  `ThreeCauseModel`, which also needs at least three modes), or the
  weighted problem is singular at some pixel. Since 0.15.0 the rank is
  judged without regard to the units of the columns; before, a density
  in m^-2 made a good matrix look like rank 1, and `compare_mode_sets`
  then left out every subset without saying so;
- the shift maps do not match in shape or number;
- a shift error (`sigmas`) is zero or negative in `MultiModeModel`,
  `ThreeCauseModel`, `bayesian_map_inversion`, the calibration and
  planning tools, is zero, negative, NaN or infinite in
  `compare_mode_sets` (which also refuses a `K` that is not (m, 2)),
  or negative in
  `SeparationModel` (zero is allowed there; NaN marks a masked pixel
  and is passed through as NaN);
- `bayesian_map_inversion` gets NaN or infinite shifts or error bars
  without `fill_masked=True`, missing values with a smoothness weight
  of zero, so little data that the unmasked shifts cannot fix both
  fields, per-pixel error bars of the wrong shape, a negative, NaN or
  infinite smoothness weight (NaN and infinity are refused since
  0.13.0), or asks for exact error bars above `max_dense` unknowns
  where they need one sparse solve per unknown (per-pixel error bars
  or missing values; since 0.17.0 not otherwise); with
  `shift_correlation` (new in 0.17.0), a correlation matrix that is not
  positive definite or has the wrong shape, everything
  `MultiModeModel` refuses in it, or a NaN in it without
  `fill_masked=True`;
- `bayesian_log_evidence` gets a smoothness weight that is not
  positive, `choose_smoothing` a `search_range` that is not a finite
  number above 1, or either a map of a single pixel (all new in
  0.17.0);
- `ThreeCauseModel` gets a pixel where fewer than three modes have a
  finite sigma (new in 0.17.0, with infinite sigmas allowed);
- `MultiModeModel` or `ThreeCauseModel` gets a number of error bars
  other than one per mode, or shift maps of different shapes (since
  0.13.0 the message says which); `MultiModeModel` gets a pixel where
  fewer than two modes have a finite sigma (since 0.16.0 always; before,
  only when the rounding of the singular system happened to say so);
- `shift_correlation` of `MultiModeModel`, `ThreeCauseModel` or
  `multimode_with_calibration` is given without sigmas, is not
  symmetric, has a diagonal other than 1 or an entry that is infinite
  or outside [-1, 1], has the wrong shape, or is not positive definite
  at a pixel (for example a correlation of exactly +1 or -1, which
  `SeparationModel` accepts); or a dict key that is not a pair of two
  different mode indices, or a pair given twice (all new in 0.16.0; NaN
  marks a masked pixel);
- `compare_mode_sets` gets a `mode_names` list whose length is not the
  number of modes, and `design_references` an `n_pick` that is not a
  whole number (both new in 0.16.0); with `fit_offset=True`,
  `design_references` gets candidates that all lie on one straight line
  or an `n_pick` below 3 (new in 0.17.0);
- a peak fit gets too few points (5 for a Lorentzian with a constant
  baseline, 6 with a linear baseline or for a Voigt), non-finite data,
  an unknown `baseline` name, or a non-positive starting width;
- the two fit windows are reversed, overlap, or hold too few points,
  the `baseline` name is unknown, or a reference frequency `ref1`,
  `ref2` is NaN or infinite (`fit_two_modes`, and `fit_map` before
  fitting any pixel; the reference check is new in 0.13.0); `fit_map` also refuses a wavenumber axis
  that contains NaN or infinity, a `min_snr` that is not positive, or
  a `fwhm_range` that is not (lo, hi) with 0 <= lo < hi;
- a CSV file has the wrong header or field count, a wavenumber axis
  that is not strictly increasing or contains NaN or infinity, a pixel
  grid with holes, or a pixel with its own wavenumber axis;
- a text table (`load_spectrum_table`, `load_map_table`) has lines
  without the requested numeric columns, a NaN or infinite wavenumber
  or stage position, a wavenumber axis that repeats a value or is not
  monotonic, stage positions that do not form a complete rectangle, or
  a pixel with its own wavenumber axis or number of points; a `decimal`
  other than `"."` or `","`, or `decimal=","` with a comma delimiter
  (new in 0.17.0);
- calibration reference states lie on one line through the origin of
  the (strain, density) plane (the two lever arms cannot be told
  apart; since 0.14.0 this is judged without regard to the units, so
  a density in cm^-2 is accepted), there are fewer than 2 of them, or fewer than 3 when no
  `sigmas` are given; with `fit_offset=True`, the states lie on any
  one straight line, or there are fewer than 4 of them without
  `sigmas`; `sigmas` whose shape fits neither the points nor the
  modes;
- `CalibrationResult.coefficients` is asked to package other than two
  modes, or `separation_with_calibration` gets such a calibration
  (`multimode_with_calibration` takes any number);
- `shift_correlation` lies outside [-1, 1] or is infinite, is given
  without both shift errors, or does not fit the map shape (new in
  0.14.0; NaN marks a masked pixel);
- `compare_mode_sets` gets a `subset_size` that is not a whole number
  from 2 to the number of modes (before 0.14.0 it returned an empty
  list);
- a peak fit (`fit_lorentzian`, `fit_two_modes`, `fit_map` and, since
  0.16.0, `fit_voigt`) gets a `noise` setting other than `"constant"`
  or `"varying"`;
- `region_mean` or `region_contrast` gets a region that is not a
  boolean map of the map's shape, a region without a usable pixel, a
  shift error that is not positive in a pixel it uses, two regions that
  share pixels, a `ref_sigma` that is not two finite, non-negative
  numbers, a lever-arm matrix that is singular, or a calibration with
  other than two modes; and a shift correlation of exactly +1 or -1,
  for which the homogeneity check is undefined;
- `region_profile` gets bins that are not at least two finite,
  strictly increasing edges, a coordinate map of another shape than the
  shift maps, or a bin without a usable pixel (choose wider bins), and
  everything `region_mean` refuses; `RegionProfile.integrated_excess`
  gets a `bulk` index that is not a bin, a `quantity` other than
  `"strain"` or `"density"`, or widths that are not one finite number
  per bin; `combination` gets weights that are not one finite number
  per bin; `contrast` gets the same bin twice or an index that is not a
  bin (all new in 0.15.0);
- the anti-Stokes ratio is at or above the calibration constant, or a
  temperature, frequency, ratio or constant is not positive.

## Limits, and what is deliberately not included

- The model is linear: each shift is a fixed lever arm times each
  cause. Where a material responds nonlinearly (graphene doping, the
  W-based doping behavior above), no linear density coefficient is
  shipped.
- No constants beyond the three cited sets. Response coefficients
  depend on material, mode pair, laser wavelength and substrate; a
  measurement tool that ships unverified constants propagates wrong
  results. For any other system you provide the numbers (from the
  literature or from `calibrate_lever_arms`) and the mandatory
  `reference` field makes their origin travel with the analysis.
- The smoothing weights of the Bayesian inversion are yours to set, or
  (since 0.17.0) `choose_smoothing` picks them by their evidence. That
  choice assumes that the shift error bars are right and that the
  fields change gradually, as draws from the smoothness prior do; it
  cannot check either assumption, and for a field with sharp steps it
  gives a compromise that blurs them (example 20). The prior is the
  same everywhere on the map; weights that change from region to
  region are not offered. Pixels the inversion fills
  (`fill_masked=True`) are interpolations from their neighbors, not
  measurements, and its posterior error bars are those of the Bayesian
  model, not a frequency guarantee for one map (example 21).
- Peak-fit error bars are linearized estimates. The default assumes
  uncorrelated noise of the same size at every spectral point; with
  shot noise it gives error bars that are too small (example 18), and
  `noise="varying"` should be used. Neither setting covers noise that
  is correlated between neighboring points (for example after
  smoothing or interpolation of the spectra): that needs a model of the
  noise correlation along the spectrum, which one fit window is too
  short to estimate reliably, and a guessed correlation length would
  give error bars that only look exact. Since 0.16.0 `fit_voigt` takes
  `noise` as well.
- By default `fit_two_modes` fits each peak in its own window, and the
  tail of the other peak can shift a fitted center (by 0.08 cm^-1 in
  example 13; the round-trip test allows 5e-3 cm^-1). `joint=True`
  removes this, provided no third peak lies anywhere from the lower
  edge of the first window to the upper edge of the second. Since 0.18.0
  it fits two Voigt peaks as well (`profile="voigt"`, example 22), but
  only in `fit_two_modes`: `fit_map` fits Lorentzians, so a Voigt map
  needs `fit_two_modes` in a loop over the pixels, and the separate
  window fits of `profile="voigt"` take a constant baseline only. The
  two fitted centers are
  then correlated; pass that correlation to the inversion with
  `shift_correlation` (two modes since 0.14.0; `MultiModeModel`,
  `ThreeCauseModel` and `multimode_with_calibration` since 0.16.0). The
  package computes such a correlation only for the two peaks of one
  joint fit; for any other pair of modes you have to supply it
  (`bayesian_map_inversion` takes it too since 0.17.0).
- `min_snr` and `fwhm_range` in `fit_map` are off by default and their
  values are your choice; the package does not decide what counts as
  "no peak" for your data.
- `load_map_table` groups stage positions by exact value (or after
  rounding with `decimals`) and needs one shared wavenumber axis. It
  does not resample spectra onto a common axis, on purpose:
  interpolation makes the noise of neighboring points correlated, which
  the peak-fit error bars do not cover (see above). It does not read
  vendor binary formats: their layouts are not openly specified, and
  without sample files there would be nothing to test a reader
  against. Decimal commas are read since 0.17.0 (`decimal=","`).
- `design_references` (both settings) is a greedy choice, one state at
  a time: a good heuristic, not a proof of the best subset. On the
  candidates of example 7 it does as well as an exhaustive search.
- `separation_with_calibration` and `multimode_with_calibration` are
  first-order in the calibration errors. The calibration part is
  common to all pixels, so it does not average down over a map. The
  chi-square check of `multimode_with_calibration` ignores the
  calibration uncertainty: the leftover mismatch of a pixel then depends
  on the calibration errors through the unknown strain and density
  themselves, and a check that accounts for this has not been worked out
  and tested here. `calibrate_lever_arms` fits each mode on its
  own, so the lever arms of different modes are taken as uncorrelated;
  `shift_correlation` covers correlated errors in the map, not in the
  calibration measurements. Fitting all modes of a calibration together
  with correlated errors would change its per-mode chi-square check and
  every tool that uses its covariance (both propagation tools and the
  region tools); it is not done.
- `region_mean` and `region_contrast` work with two modes (a version
  for three or more modes has not been written). They treat
  the shift noise of different pixels as independent, which holds for
  separately measured spectra but not after spatial smoothing, and not
  for the output of `bayesian_map_inversion`. The mean is the plain
  average over the pixels used. When the homogeneity check fails, the
  spread between pixels is real variation: the error bar then
  describes the average of those pixels, not a typical pixel.
- `region_profile` has the same limits: two modes, independent pixels,
  plain averages, and a calibration part that is first order. Reading
  `integrated_excess` as the excess per unit length of an edge assumes
  a straight edge, a coordinate that is the distance from it, and bins
  that cover the whole strip next to the edge; the bin mean stands for
  the whole bin, so bins should be narrow where the profile changes
  fast. The bulk bin must really be far from the edge: whatever excess
  it still holds is subtracted from every other bin.
- The A-optimality ranking of `compare_mode_sets` (the sum of the
  strain and the density variance) depends on the units, as any sum of
  quantities in different units does; with the density in cm^-2 the
  density variance decides alone. The D-optimality value ranks the
  subsets alike in any unit.
- `fit_map` on pixels without a peak: a fit to pure noise can run away
  along a path that a change in the last digit sends elsewhere. Such
  pixels are nearly always masked, but whether the reason code says 3
  ("did not converge") or 4 ("fitted center outside its window") can
  differ between machines, and so can, without `min_snr`, whether a
  rare one is kept (`min_snr` is the remedy, example 12).
