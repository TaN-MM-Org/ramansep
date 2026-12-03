# Tutorials

Three scripts in `examples/` go from "measured" data to a final result
with error bars. The data are synthetic, made in each script with a
fixed seed. Each script runs in about a second and prints the output
shown here, which is also pasted at the top of the script. A test
checks that they still print exactly this.

## From a calibration and a map to the charge at an edge

`python examples/tutorial_edge_charge.py` calibrates the A'1 and
2LA(M) lever arms of MoS2 with a strain stage and a gate, starting from
an unknown state (`fit_offset=True`). It then fits a 10 x 14 map of a
ribbon whose outer two columns on each side carry extra electrons
(`fit_map` with `min_snr=3`; row 0 lies off the flake), and compares
the edge columns with the interior (`region_mean`,
`region_contrast`). The true lever arms are those of `mos2_a1_2la()`;
all other numbers are illustrative.

```
Calibration (8 reference states, offsets fitted):
  A'1    strain arm  -5.00 +/- 0.27   density arm  -2.10 +/- 0.09
  2LA(M) strain arm -21.06 +/- 0.27   density arm  -0.05 +/- 0.09
Map: 10 x 14 pixels, 14 masked (reasons: {3: 10, 4: 1, 5: 3})
Interior (90 pixels): strain +0.0992 +/- 0.0144 %, density +0.028 +/- 0.103 (1e13 cm^-2)
  error parts, strain : shifts 0.0001, calibration 0.0013, reference 0.0143
  error parts, density: shifts 0.0007, calibration 0.0131, reference 0.1018
  homogeneity: chi2 = 201.6 for 178 dof, p = 0.11
Edge (36 pixels): strain +0.0987 +/- 0.0144 %, density +0.270 +/- 0.103 (1e13 cm^-2)
Edge minus interior: strain -0.0005 +/- 0.0010 %, density +0.242 +/- 0.010 (1e13 cm^-2)
  error parts, density: shifts 0.0013, calibration 0.0102, reference 0 (cancels)
  = 2.42e+12 +/- 1.0e+11 electrons per cm^2 more at the edge (true: 2.30e+12)
```

The mean density of each region carries an error bar of 0.103 (in
1e13 cm^-2). Almost all of it comes from the uncertainty of the
pristine reference frequencies (0.2 and 0.3 cm^-1), which shifts
every pixel alike. In the difference, edge minus interior, that part
cancels exactly, and the calibration part shrinks with the size of
the difference. The extra charge at the edge comes out as
2.42e12 +/- 0.10e12 cm^-2 (true value 2.30e12), about ten times better
known than either mean. The homogeneity check finds no variation
inside the interior beyond the noise (p = 0.11).

## Two overlapping peaks and correlated errors

`python examples/tutorial_overlapping_peaks.py` uses the MoS2 E' and
A'1 peaks with the lever arms of `mos2_eprime_a1()`, made broad (FWHM
14 and 16 cm^-1, illustrative) so that they overlap.

```
True shifts: E' -0.497, A'1 -0.690 cm^-1
Separate windows: E' +1.427 +/- 0.133, A'1 -1.631 +/- 0.080 cm^-1
Joint fit:        E' -0.506 +/- 0.064, A'1 -0.650 +/- 0.055 cm^-1, correlation +0.41
Error bars of one spectrum, independent errors vs with the correlation:
  strain  0.0163 vs 0.0154 %
  density 0.0332 vs 0.0261 (1e13 cm^-2)
400 repeats: spread of the results vs the median error bars
  strain  spread 0.0173, error bar 0.0176 (independent) / 0.0167 (correlated)
  density spread 0.0284, error bar 0.0361 (independent) / 0.0287 (correlated)
```

Fitting each peak in its own window puts the tail of the other peak
into the fit and moves the shifts by 1.9 and 0.9 cm^-1. The joint fit
(`joint=True`) recovers them within their error bars and reports a
correlation of +0.41 between the two fitted centers. Over 400 repeats,
the density error bar that treats the two shifts as independent
(0.036) is 27 % larger than the actual spread (0.028). Passing the
correlation (`shift_correlation=`) gives 0.029, in agreement with the
spread.

## The profile across an edge, and the extra charge per micrometer of edge

`python examples/tutorial_edge_profile.py` (new in 0.15.0) calibrates
the A'1 and 2LA(M) lever arms of MoS2 on six reference states, fits a
12 x 24 map of a ribbon 480 nm wide (20 nm per pixel), and averages
strain and density in bins of the distance from the nearer edge
(`region_profile`). It then integrates the extra density over that
distance (`RegionProfile.integrated_excess`), which gives the extra
electrons per unit length of edge. The true lever arms are those of
`mos2_a1_2la()`; the profiles (0.5e13 cm^-2 extra electrons at the
edge, falling off over 30 nm; tension relaxed by 0.05 % at the edge,
over 40 nm) and all other numbers are illustrative.

```
Calibration (6 reference states): A'1 arms -4.86 +/- 0.21, -2.28 +/- 0.09; 2LA(M) arms -20.86 +/- 0.21, +0.05 +/- 0.09
Map: 12 x 24 pixels, 0 masked
Profile (distance from the nearest edge, nm):
  bin   distance  pixels   strain (%)           density (1e13 cm^-2)   p
  0-20      10.0      24   +0.0628 +/- 0.0144   +0.374 +/- 0.093   0.41
  20-40     30.0      24   +0.0774 +/- 0.0143   +0.214 +/- 0.093   0.72
  40-60     50.0      24   +0.0866 +/- 0.0143   +0.120 +/- 0.093   0.75
  60-80     70.0      24   +0.0919 +/- 0.0143   +0.082 +/- 0.093   0.87
  80-100    90.0      24   +0.0952 +/- 0.0143   +0.059 +/- 0.093   0.37
  100-140  120.0      48   +0.0969 +/- 0.0143   +0.052 +/- 0.093   0.34
  140-240  190.0     120   +0.1000 +/- 0.0143   +0.039 +/- 0.093   0.75
Correlation of the density errors of the first and the last bin: +0.985
Excess density integrated over the distance (1e13 cm^-2 nm):
  13.60 +/- 0.72 (shifts 0.27, calibration 0.67, reference 0.00)
  error bar if the bins were treated as independent: 14.13
  = 1360 +/- 72 extra electrons per micrometer of edge (true: 1440)
```

Every bin carries an error bar of about 0.093 (in 1e13 cm^-2). Almost
all of it (0.092) comes from the uncertainty of the reference
frequencies, which shifts all bins alike. That is why the errors of the
first and the last bin are correlated (+0.985), and why the profile has
to carry the covariance between its bins. The integrated excess is a
sum of differences, so the reference error cancels in it, and its
error bar is 0.72. Adding up the error bars of the bins as if they were
independent gives 14.13 instead, about twenty times too large. The
result, 1360 +/- 72 extra electrons per micrometer of edge, lies 1.1
error bars from the true value of the simulation (1440, from the true
density map averaged over the same bins); most of its
error comes from the calibration (0.67 of the 0.72). The homogeneity
check (`p`) finds no variation inside any bin beyond the noise.
