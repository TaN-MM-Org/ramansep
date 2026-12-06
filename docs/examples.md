# Examples

Each example below runs as written, and the output shown is what it
printed with ramansep 0.17.0 (example 22: 0.18.0). Unless a value is said to come from a
cited source, it is an illustrative value chosen for the example. The
repository also has a longer demo, `examples/synthetic_map.py`, that
inverts a noisy synthetic 128 x 128 map and plots it with matplotlib,
and three end-to-end [tutorials](tutorials.md).

## 1. Strain and charge at two spots of a MoS2 ribbon

The shifts here are the ones quoted by the source paper (Mahim and
Rahman, under review) from tip-enhanced Raman maps (maps taken with a
sharp metal tip that gives nanometer resolution; Krayev et al., Appl.
Phys. Lett. 128, 203102 (2026)); the 0.1 cm^-1 shift error is
illustrative.

```python
import numpy as np
import ramansep as rs

model = rs.SeparationModel(rs.mos2_a1_2la())    # monolayer MoS2, A'1 + 2LA(M)

# Peak shifts (cm^-1) quoted by the source paper at two spots:
# the ribbon edge (A'1 -0.5, 2LA(M) 0.0) and an interior spot (-0.6, -2.8).
dw_a1 = np.array([-0.5, -0.6])
dw_2la = np.array([0.0, -2.8])
res = model.invert(dw_a1, dw_2la, sigma1=0.1, sigma2=0.1)   # 0.1 cm^-1: illustrative

for name, i in [("edge", 0), ("interior", 1)]:
    print(f"{name:8s} strain {res.strain[i]:+.3f} +/- {res.strain_sigma[i]:.3f} %   "
          f"electrons {res.density[i] * 1e13:+.2e} +/- {res.density_sigma[i] * 1e13:.1e} cm^-2")
print(f"condition number of the matrix: {res.condition_number:.1f}")
```

```
edge     strain +0.000 +/- 0.005 %   electrons +2.27e+12 +/- 4.7e+11 cm^-2
interior strain +0.134 +/- 0.005 %   electrons -3.78e+11 +/- 4.7e+11 cm^-2
condition number of the matrix: 10.1
```

The edge carries about 2.3e12 electrons per cm^2 and no strain; the
interior spot is under 0.134 % tension, and its density is within one
error bar of zero. These match the paper's separations; the test
suite checks them (see below). `res.correlation` gives the
per-pixel correlation of the two estimates.

## 2. Choosing a mode pair

```python
import numpy as np
import ramansep as rs

sig = 0.1                                        # illustrative shift error, cm^-1
paper = rs.SeparationModel(rs.mos2_a1_2la()).invert(0.0, 0.0, sig, sig)
optical = rs.SeparationModel(rs.mos2_eprime_a1()).invert(0.0, 0.0, sig, sig)
print(f"A'1 + 2LA(M): strain error {float(paper.strain_sigma):.4f} %")
print(f"E'  + A'1   : strain error {float(optical.strain_sigma):.4f} %")
print(f"ratio: {float(optical.strain_sigma / paper.strain_sigma):.1f}")
```

```
A'1 + 2LA(M): strain error 0.0048 %
E'  + A'1   : strain error 0.0257 %
ratio: 5.4
```

Both optical modes E' and A'1 move only a little with strain, so with
the same shift errors that pair gives a strain error about five times
larger than the A'1 + 2LA(M) pair. The error bars depend only on the
lever arms and the shift errors, so this comparison can be made before
measuring anything.

## 3. From a map file to strain and charge maps

```python
import os, tempfile
import numpy as np
import ramansep as rs
from ramansep import lorentzian

coeffs = rs.mos2_a1_2la()
model = rs.SeparationModel(coeffs)

# An illustrative 4 x 5 map: known strain (%) and electron density (1e13 cm^-2).
rng = np.random.default_rng(3)
strain = rng.uniform(-0.1, 0.1, (4, 5))
density = rng.uniform(0.0, 0.2, (4, 5))
dw1, dw2 = model.forward(strain, density)

# Make a spectrum for every pixel: two Lorentzian peaks plus noise.
x = np.linspace(380.0, 480.0, 401)
cube = np.empty((4, 5, x.size))
for i in range(4):
    for j in range(5):
        cube[i, j] = (lorentzian(x, 404.7 + dw1[i, j], 3.0, 800.0, 50.0)
                      + lorentzian(x, 452.0 + dw2[i, j], 4.0, 500.0, 0.0)
                      + rng.normal(0.0, 3.0, x.size))
cube[3, 4, 100] = np.nan                         # one broken pixel

path = os.path.join(tempfile.mkdtemp(), "map.csv")
rs.save_map_csv(path, x, cube)                   # the documented file format

x2, cube2 = rs.load_map_csv(path)
fits = rs.fit_map(x2, cube2, window1=(395, 415), window2=(440, 465),
                  ref1=404.7, ref2=452.0)
print("masked pixels:", fits.n_masked, "at", np.argwhere(~fits.ok).tolist())

inv = model.invert(fits.dw1, fits.dw2, fits.sigma1, fits.sigma2)
ok = fits.ok
z_s = np.abs(inv.strain - strain)[ok] / inv.strain_sigma[ok]
z_d = np.abs(inv.density - density)[ok] / inv.density_sigma[ok]
print(f"typical error bars: strain {np.median(inv.strain_sigma[ok]):.4f} %, "
      f"density {np.median(inv.density_sigma[ok]) * 1e13:.1e} cm^-2")
print(f"pixels whose error is within 3 error bars: strain {(z_s < 3).sum()} of {ok.sum()}, "
      f"density {(z_d < 3).sum()} of {ok.sum()}")
print("strain at the broken pixel:", inv.strain[3, 4])
```

```
masked pixels: 1 at [[3, 4]]
typical error bars: strain 0.0002 %, density 1.3e+10 cm^-2
pixels whose error is within 3 error bars: strain 19 of 19, density 19 of 19
strain at the broken pixel: nan
```

The map file is plain CSV with the header `row,col,wavenumber_cm1,counts`
(0-based pixel indices, one shared wavenumber axis). A single spectrum
uses `wavenumber_cm1,counts` (`save_spectrum_csv`, `load_spectrum_csv`).
To read the plain text tables that instruments export, see example 16.
`fit_map` fits both peaks at every pixel. A pixel is masked (NaN in all
four output maps, `False` in `fits.ok`) when its counts are not finite,
a fit stops with an error or does not converge, a fitted center ends
up outside its window, or a fitted peak height is zero or negative (a
dip is not a Raman peak; this check is new in 0.12.0). `fits.reason`
records, per pixel, why it was masked (`rs.MASK_REASONS` spells out
the codes). Maps with pixels that carry no peak at all need one more
check, `min_snr` (example 12). Mistakes in the settings themselves
(window limits, `baseline` name, a wavenumber axis containing NaN) are
refused with an error before any pixel is fitted.
The per-pixel inversion keeps masked pixels as NaN and does not touch
their neighbors. For spectra on a sloped background, pass
`baseline="linear"`; for peaks close enough to overlap, pass
`joint=True` (example 13).

## 4. Three peaks, and a check that the model holds

```python
import numpy as np
import ramansep as rs

# Lever arms (cm^-1 per unit strain, per unit density) of three modes.
# Rows 1-2 are the MoS2 A'1 and 2LA(M) values; row 3 is an invented,
# illustrative third mode.
K = np.array([[-5.1, -2.2],
              [-20.9, 0.0],
              [-8.0, -1.1]])
sig = [0.15, 0.10, 0.12]                         # illustrative shift errors, cm^-1
mm = rs.MultiModeModel(K, mode_names=["A'1", "2LA(M)", "X"])

rng = np.random.default_rng(3)
strain = rng.normal(0, 0.2, (30, 30))
density = rng.normal(0, 1.0, (30, 30))
shifts = [s + rng.normal(0, e, s.shape) for s, e in zip(mm.forward(strain, density), sig)]
shifts[2][10:15, :] += 2.0                       # rows 10-14: a cause the model does not know

res = mm.invert(shifts, sigmas=sig)
print("degrees of freedom of the check:", res.dof)
print(f"median p-value, rows 10-14 : {np.median(res.p_value[10:15]):.1e}")
print(f"median p-value, other rows : {np.median(res.p_value[:10]):.2f}")

for r in rs.compare_mode_sets(K, sig, mode_names=["A'1", "2LA(M)", "X"]):
    print(r["names"], f"var_strain {r['var_strain']:.2e}  var_density {r['var_density']:.2e}")
print(f"all three     var_strain {res.strain_sigma[0, 0]**2:.2e}  var_density {res.density_sigma[0, 0]**2:.2e}")
```

```
degrees of freedom of the check: 1
median p-value, rows 10-14 : 1.0e-43
median p-value, other rows : 0.50
["A'1", '2LA(M)'] var_strain 2.29e-05  var_density 4.77e-03
['2LA(M)', 'X'] var_strain 2.29e-05  var_density 1.31e-02
["A'1", 'X'] var_strain 6.74e-04  var_density 1.26e-02
all three     var_strain 2.21e-05  var_density 3.65e-03
```

With more peaks than causes, `MultiModeModel` uses weighted least
squares (each peak weighted by 1/sigma^2). The extra peak shrinks the
error bars and makes the chi-square check possible: the rows with the
hidden extra shift stand out with p-values near zero, while elsewhere
the p-values scatter around 0.5 as they should. With exactly two peaks
there is no check (`dof` is 0, `chi2_map` and `p_value` are `None`).
`compare_mode_sets` ranks every subset of the modes (pairs by default)
that can separate the two causes by the sum of the two variances
(squared error bars), smallest first.

## 5. Smoothing a whole map

```python
import numpy as np
import ramansep as rs

K = np.array([[-2.3, 1.1], [-0.9, -1.7], [0.4, 2.2]])   # illustrative, non-physical
sig = np.array([0.03, 0.05, 0.02])                      # cm^-1

# A smooth illustrative truth on a 12 x 12 map, measured with noise.
yy, xx = np.mgrid[0:12, 0:12]
strain = 0.002 * xx                                     # gentle gradient
density = 0.01 + 0.001 * yy
rng = np.random.default_rng(7)
shifts = np.einsum("mj,jhw->mhw", K, np.stack([strain, density])) \
    + rng.normal(size=(3, 12, 12)) * sig[:, None, None]

for lam in (0.0, 1000.0, 10000.0):
    r = rs.bayesian_map_inversion(K, shifts, sig, lam_strain=lam, posterior_sigma=True)
    err = np.sqrt(np.mean((r.strain - strain) ** 2))
    print(f"lam = {lam:6.0f}: mean strain sigma {r.strain_sigma.mean():.4f}, "
          f"RMS strain error {err:.4f}")

shifts[0, 2, 3] = np.nan                                # a masked pixel
try:
    rs.bayesian_map_inversion(K, shifts, sig, lam_strain=100.0)
except ValueError as err:
    print("refused:", str(err)[:60], "...")
```

```
lam =      0: mean strain sigma 0.0123, RMS strain error 0.0115
lam =   1000: mean strain sigma 0.0101, RMS strain error 0.0078
lam =  10000: mean strain sigma 0.0057, RMS strain error 0.0039
refused: shifts contain non-finite values; the smoothness prior coupl ...
```

`bayesian_map_inversion` solves the whole map at once, adding a
penalty `lam` times the squared differences between neighboring
pixels (a "smoothness prior"; `lam_strain` and `lam_density` can
differ). It is one linear system, solved exactly. At `lam = 0`
it gives the same answer as the pixel-by-pixel inversion, and a larger
`lam` never increases the error bars. Smoothing helps only when the
real fields are smooth, as they are here by construction. You choose
`lam`, or (since 0.17.0) let `choose_smoothing` pick it from the data
(example 20). Masked (NaN)
pixels are refused by default because the prior links every pixel to
its neighbors; `fill_masked=True` fills them from their neighbors
instead, and `sigmas` may be given per pixel (example 14).
With one error bar per mode and no missing values, the system is
solved in the eigenvectors of the pixel grid (since 0.17.0; about 200
times faster than the sparse solve of 0.16.0 for 200 x 200 pixels, with
the same maps up to a relative 1.4e-13), and the exact per-pixel error
bars (`posterior_sigma=True`) come from the same eigenvectors, at any
map size. Otherwise the error bars need one sparse solve per unknown,
and they are refused above `max_dense` = 4096 unknowns (two per
pixel) unless you raise that limit (before 0.17.0 this limit applied
in both cases). The answer does not depend on the units of the lever
arms (for example a density in cm^-2 instead of 1e13 cm^-2; before
0.15.0 that changed the maps in the fourth digit).

## 6. Measuring the lever arms on your own instrument

```python
import numpy as np
import ramansep as rs

# Reference states you prepared: strain (%) from a strain stage,
# electron density (1e13 cm^-2) from a gate. Illustrative values.
strain = np.array([0.0, 0.4, 0.8, 0.0, 0.3, 0.6, 0.2, 0.0])
density = np.array([0.0, 0.0, 0.0, 0.9, 0.6, 0.3, 1.2, 0.5])

# Pretend the true lever arms are the MoS2 A'1 / 2LA(M) values and
# measure the shifts with 0.1 cm^-1 noise.
K_true = np.array([[-5.1, -2.2], [-20.9, 0.0]])
rng = np.random.default_rng(1)
shifts = np.column_stack([strain, density]) @ K_true.T + rng.normal(0, 0.1, (8, 2))

cal = rs.calibrate_lever_arms(strain, density, shifts, sigmas=0.1,
                              mode_names=["A'1", "2LA(M)"])
np.set_printoptions(precision=2, suppress=True)
print("fitted lever arms:\n", cal.K)
print("their error bars:\n", cal.K_sigma)
print("chi2 / dof per mode:", cal.chi2 / cal.chi2_dof)

model = rs.SeparationModel(cal.coefficients(reference="stage + gate calibration, illustrative"))
print(model.coefficients.reference)

try:                                             # a strain-only sweep
    rs.calibrate_lever_arms(strain[:3], density[:3], shifts[:3], sigmas=0.1)
except ValueError as err:
    print("refused:", err)
```

```
fitted lever arms:
 [[ -5.    -2.27]
 [-20.9    0.03]]
their error bars:
 [[0.09 0.06]
 [0.09 0.06]]
chi2 / dof per mode: [0.09 0.56]
stage + gate calibration, illustrative
refused: reference states are collinear in the (strain, density) plane, so the strain and density lever arms are not separately identifiable; add a reference point off that line (e.g. a gated point to a strain-only sweep)
```

`calibrate_lever_arms` fits each mode's two lever arms by weighted
least squares from reference states of known strain and density. With
`sigmas` given, the error bars are the exact result for that noise
level, and `chi2 / dof` near 1 says the straight-line model and your
stated errors agree. Without `sigmas`, the error bars are estimated
from the scatter of the fit, which needs at least 3 reference points.
A sweep that changes strain only (or strain and charge in fixed
proportion) cannot tell the two lever arms apart, so it is refused.
This fit assumes the shifts are measured from the true pristine
frequencies and that strain and density are known in absolute terms.
If they are known only relative to the starting state of the sample,
use `fit_offset=True` (example 17).
`cal.K` of a calibration with three or more modes goes straight into
`MultiModeModel`.

## 7. Planning the calibration before measuring it

```python
import numpy as np
from ramansep import plan_calibration, design_references, repeats_for_sigma

# Four planned reference states, 0.15 cm^-1 expected shift error (illustrative).
plan = plan_calibration(strain=[0.0, 0.3, 0.6, 0.0],
                        density=[0.0, 0.0, 0.1, 0.8], sigmas=0.15)
print("identifiable:", plan["identifiable"])
print("expected error bars (strain arm, density arm):", plan["K_sigma"].round(3))

# States the stage and gate can reach; which 4 are worth measuring?
eps = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.25])
rho = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.8, 0.8])
pick = design_references(eps, rho, n_pick=4, sigmas=0.15)
print("measure candidates:", pick["indices"])

r, plan_r = repeats_for_sigma(0.1, eps[pick["indices"]], rho[pick["indices"]], sigmas=0.15)
print(f"repeat that set {r} times -> worst error bar {plan_r['K_sigma'].max():.3f}")

line = plan_calibration([0.1, 0.2, 0.4], [0.0, 0.0, 0.0], sigmas=0.15)
print("strain-only sweep identifiable:", line["identifiable"])

# The same choice for a calibration with a fitted offset (example 17).
off = design_references(eps, rho, n_pick=4, sigmas=0.15, fit_offset=True)
for name, idx in (("chosen for the offset fit", off["indices"]),
                  ("chosen above              ", pick["indices"])):
    sd = plan_calibration(eps[idx], rho[idx], 0.15, fit_offset=True)["K_sigma"]
    print(f"{name}: {idx}, offset-fit error bars {sd.round(3)}")
```

```
identifiable: True
expected error bars (strain arm, density arm): [0.225 0.187]
measure candidates: [8, 5, 7, 4]
repeat that set 6 times -> worst error bar 0.092
strain-only sweep identifiable: False
chosen for the offset fit: [8, 5, 0, 7], offset-fit error bars [0.379 0.197]
chosen above              : [8, 5, 7, 4], offset-fit error bars [0.788 0.371]
```

Because the calibration is a linear fit, the error bars it will
report depend only on which reference states you prepare and on the
shift errors, not on the measured shifts. `plan_calibration` computes
them in advance. `design_references` picks states one at a time, each
time taking the one that shrinks the joint uncertainty most (the
"D-optimal" rule; F. Pukelsheim, Optimal Design of Experiments, SIAM
(2006)); this is a good heuristic, not a guarantee of the best
possible subset. `repeats_for_sigma` uses the fact that repeating the
whole set `r` times divides the covariance by `r`. `design_references`
and `repeats_for_sigma` refuse a candidate set that lies on one line.
When the starting state of the sample is unknown and the calibration
fits an offset (example 17), the best states are different: the offset
must be pinned down too, and only the spread of the states about their
mean helps the lever arms. `design_references(..., fit_offset=True)`
(new in 0.17.0) picks for that fit: the same determinant rule, applied
to the information about the two lever arms alone, with the offset as
a nuisance parameter. Here it keeps the unstrained,
ungated state 0, and its error bars are about half those of the set
chosen for the fit through zero. On these candidates its picks are as
good as the best subsets of an exhaustive search, for 3 to 6 picks
(checked in the tests).

## 8. How much of the error bar comes from the calibration

```python
import numpy as np
from ramansep import calibrate_lever_arms, separation_with_calibration

# Five reference states (illustrative) and noise-free shifts from the
# MoS2 A'1 / 2LA(M) lever arms; the calibration is told they carry 0.2 cm^-1 errors.
K_true = np.array([[-5.1, -2.2], [-20.9, 0.0]])
eps = np.array([0.0, 0.4, 0.8, 0.0, 0.3])
rho = np.array([0.0, 0.0, 0.2, 0.9, 0.6])
cal = calibrate_lever_arms(eps, rho, np.column_stack([eps, rho]) @ K_true.T, sigmas=0.2)

out = separation_with_calibration(cal, dw1=-2.0, dw2=-8.0, sigma1=0.1, sigma2=0.1)
print(f"strain  {float(out['strain']):.4f} %")
print(f"  error from the spectra     {float(out['strain_sigma_shifts']):.4f}")
print(f"  error from the calibration {float(out['strain_sigma_calibration']):.4f}")
print(f"  total                      {float(out['strain_sigma']):.4f}")
print(f"density {float(out['density']):.4f} x 1e13 cm^-2")
print(f"  error from the spectra     {float(out['density_sigma_shifts']):.4f}")
print(f"  error from the calibration {float(out['density_sigma_calibration']):.4f}")
print(f"  total                      {float(out['density_sigma']):.4f}")
```

```
strain  0.3828 %
  error from the spectra     0.0048
  error from the calibration 0.0040
  total                      0.0063
density 0.0217 x 1e13 cm^-2
  error from the spectra     0.0468
  error from the calibration 0.0396
  total                      0.0613
```

Other inversions treat the lever arms as exact.
`separation_with_calibration` also carries the calibration's own
uncertainty into the result, and reports the two parts separately; the
total is their quadrature sum (square root of the sum of squares). It
uses the first-order (linearized) error propagation, based on the
identity dx/dK_mj = -K^-1 E_mj x for the two-mode solution x = K^-1 y
(E_mj is the matrix with a single 1 at row m, column j). It takes
two-mode calibrations only; for three or more modes use
`multimode_with_calibration` (example 15). The calibration part comes
from one set of lever arms shared by every pixel, so it is an error
common to the whole map: unlike the spectral noise, it does not shrink
when you average many pixels.

## 9. Temperature from the anti-Stokes / Stokes ratio

```python
from ramansep import (HC_OVER_KB_CM_K, anti_stokes_ratio,
                      calibrate_anti_stokes, temperature_from_anti_stokes)

omega = 385.0                  # the mode's Raman shift, cm^-1
print(f"hc/kB = {HC_OVER_KB_CM_K:.7f} cm K")

# Calibrate once, on a spot you know is at 295 K (illustrative ratio).
C = calibrate_anti_stokes(ratio_measured=0.13, omega_cm1=omega, temperature_K=295.0)
print(f"calibration constant C = {C:.4f}")

# Later, under stronger laser power, the ratio has risen.
out = temperature_from_anti_stokes(0.17, omega, C, ratio_sigma=0.005)
print(f"T = {out['temperature']:.1f} +/- {out['temperature_sigma']:.1f} K")
print(f"with C wrongly set to 1: T = {temperature_from_anti_stokes(0.17, omega, 1.0):.1f} K")

try:
    temperature_from_anti_stokes(1.2 * C, omega, C)
except ValueError as err:
    print("refused:", str(err)[:60], "...")
```

```
hc/kB = 1.4387769 cm K
calibration constant C = 0.8500
T = 344.2 +/- 6.3 K
with C wrongly set to 1: T = 312.6 K
refused: ratio >= calibration constant: the Bose factor is strictly < ...
```

The model is `I_AS / I_S = C exp(-hc omega / (kB T))`, where `omega`
is the mode's Raman shift. The constant `C` absorbs the instrument's
response and the scattering factors; it is close to, but not exactly,
1, and assuming 1 gives a wrong temperature (as the last printed line
shows). So `C` is measured once at a known temperature. The constant
`hc/kB` is computed from the exact SI values of h, c and kB, not typed
in by hand. A ratio at or above `C` has no finite positive temperature
and is refused; it points to a wrong calibration or background
subtraction. `anti_stokes_ratio` is the forward model.

## 10. Strain, charge and temperature together

```python
import numpy as np
from ramansep import ThreeCauseModel

# Four modes; columns: shift per % strain, per 1e13 cm^-2, per kelvin.
# Invented, illustrative values -- no temperature coefficients ship with the package.
K = np.array([[-2.1, -0.8, -0.011],
              [-1.0, -2.3, -0.016],
              [-3.2, -0.4, -0.007],
              [-0.6, -1.1, -0.021]])
model = ThreeCauseModel(K)
shifts = model.forward(strain=0.2, density=0.5, temperature=40.0)   # 40 K of heating
res = model.invert(shifts, sigmas=[0.05, 0.05, 0.05, 0.05])
print(f"strain {float(res.strain):.3f} +/- {float(res.strain_sigma):.3f} %")
print(f"density {float(res.density):.3f} +/- {float(res.density_sigma):.3f} x 1e13 cm^-2")
print(f"temperature {float(res.temperature):.1f} +/- {float(res.temperature_sigma):.1f} K")

# The fourth peak was not measured at this pixel: an infinite error bar
# leaves it out.
res3 = model.invert(shifts, sigmas=[0.05, 0.05, 0.05, np.inf])
print(f"without mode 4: temperature {float(res3.temperature):.1f} "
      f"+/- {float(res3.temperature_sigma):.1f} K, p-value {res3.p_value}")
```

```
strain 0.200 +/- 0.016 %
density 0.500 +/- 0.042 x 1e13 cm^-2
temperature 40.0 +/- 4.2 K
without mode 4: temperature 40.0 +/- 19.7 K, p-value nan
```

Heating shifts peaks too, and a two-cause analysis would count that
shift as strain or charge. `ThreeCauseModel` adds a third column of
lever arms, the temperature coefficients (cm^-1 per kelvin) that you
have calibrated for your material, and needs at least three modes.
Because shifts are measured from the reference frequencies, the
"temperature" it returns is the change from the temperature at which
those references hold. With four or more modes it also returns the
chi-square check (`chi2_map`, `p_value`) and the full 3 x 3 covariance
per pixel. A pixel with a NaN shift or error bar (a pixel masked by
`fit_map`) comes out as NaN without affecting the others. An infinite
error bar means that the mode carries no information there, as in
`MultiModeModel`: the mode is left out at that pixel (since 0.17.0;
before, the pixel came out NaN). Without mode 4, which responds most
to temperature, the temperature error bar grows from 4.2 to 19.7 K,
and with three modes left there is no model check (p-value NaN).
Measuring the temperature with example 9 and comparing it
with this estimate is a direct cross-check.

## 11. Graphene: the G + 2D decomposition

```python
import warnings
import ramansep as rs

coeffs = rs.graphene_g_2d_lee2012()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    rs.SeparationModel(coeffs)                   # default condition_warn = 30
print("warning:", str(caught[0].message)[:62], "...")

model = rs.SeparationModel(coeffs, condition_warn=100)
res = model.invert(dw1=0.3, dw2=-6.84)          # G and 2D shifts, cm^-1 (illustrative)
print(f"strain {float(res.strain):.3f} %, hole-doping G shift {float(res.density):.2f} cm^-1")
```

```
warning: coefficient matrix condition number is 91.5; the mode pair is  ...
strain 0.200 %, hole-doping G shift 5.00 cm^-1
```

The G peak has barely moved here, but only because strain and doping
pushed it in opposite directions; the 2D peak separates the two. The
condition number of this set (91.5) is high mainly because its two
columns are in different units (percent and cm^-1), so the docstring
advises `condition_warn=100`. The noise amplification is moderate: a
1 cm^-1 error on both shifts costs about 0.035 % of strain and
1.6 cm^-1 of doping coordinate (asserted in the tests). The "density"
here is a G-band shift, not a carrier density; see below.

## 12. Pixels with no peak at all

```python
import warnings
import numpy as np
import ramansep as rs
from ramansep import lorentzian

# An illustrative 2 x 20 map: row 0 is off the flake (background and
# noise only, no Raman peak), row 1 carries both MoS2 peaks.
x = np.linspace(380.0, 480.0, 401)
rng = np.random.default_rng(6)
cube = np.empty((2, 20, x.size))
cube[0] = 50.0 + rng.normal(0.0, 3.0, (20, x.size))
cube[1] = (lorentzian(x, 404.7, 3.0, 40.0, 50.0) + lorentzian(x, 452.0, 4.0, 25.0, 0.0)
           + rng.normal(0.0, 3.0, (20, x.size)))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)   # overflow in runaway noise fits
    plain = rs.fit_map(x, cube, (395, 415), (440, 465), 404.7, 452.0)
    checked = rs.fit_map(x, cube, (395, 415), (440, 465), 404.7, 452.0, min_snr=3.0)

for name, f in (("without min_snr", plain), ("with min_snr=3 ", checked)):
    print(f"{name}: kept off-flake {f.ok[0].sum()} of 20, on-flake {f.ok[1].sum()} of 20")
for j in np.flatnonzero(plain.ok[0]):
    print(f"  off-flake pixel {j:2d} kept without min_snr: "
          f"dw1 {plain.dw1[0, j]:+.2f} +/- {plain.sigma1[0, j]:.2f} cm^-1")
for code in np.unique(checked.reason[0]):
    print(f"  off-flake reason {code}: {(checked.reason[0] == code).sum():2d} x {rs.MASK_REASONS[code]}")
```

```
without min_snr: kept off-flake 3 of 20, on-flake 20 of 20
with min_snr=3 : kept off-flake 0 of 20, on-flake 20 of 20
  off-flake pixel 11 kept without min_snr: dw1 +9.92 +/- 0.05 cm^-1
  off-flake pixel 15 kept without min_snr: dw1 -7.72 +/- 0.11 cm^-1
  off-flake pixel 17 kept without min_snr: dw1 -0.32 +/- 1.14 cm^-1
  off-flake reason 3: 13 x fit did not converge
  off-flake reason 4:  1 x fitted center outside its window
  off-flake reason 5:  3 x fitted peak height not positive (a dip or no peak)
  off-flake reason 6:  3 x peak height below min_snr times its error bar
```

A fit to a spectrum that holds no peak (off the flake, over a hole)
sometimes converges on a noise spike and returns a shift that looks
like a measurement: pixel 11 above reports +9.92 +/- 0.05 cm^-1 from
pure noise. `min_snr=3` masks a pixel unless each fitted peak height is
at least 3 times its own error bar (a signal-to-noise test), and
removes all such pixels here while keeping every real one; the right
threshold for your data is your choice. `fwhm_range=(lo, hi)` adds a
check on the fitted widths. Both are off by default. Before 0.12.0,
peaks with a negative fitted height were kept too: on this map 6
off-flake pixels were kept instead of 3.

## 13. Two peaks that overlap

```python
import numpy as np
import ramansep as rs
from ramansep import lorentzian

# Two broad, overlapping peaks at known positions 385 and 404 cm^-1
# (illustrative widths), no noise: both shifts should come out as zero.
x = np.linspace(360.0, 430.0, 561)
y = lorentzian(x, 385.0, 5.0, 600.0, 20.0) + lorentzian(x, 404.0, 6.0, 1000.0, 0.0)

for joint in (False, True):
    dw1, dw2, s1, s2, f1, f2 = rs.fit_two_modes(x, y, (375, 394), (395, 415),
                                                ref1=385.0, ref2=404.0, joint=joint)
    print(f"joint={joint!s:5}: dw1 {dw1:+.4f}  dw2 {dw2:+.4f} cm^-1")
print(f"correlation of the two fitted centers: {f1.center_correlation:.3f}")
```

```
joint=False: dw1 +0.0795  dw2 -0.0279 cm^-1
joint=True : dw1 +0.0000  dw2 +0.0000 cm^-1
correlation of the two fitted centers: 0.014
```

Fitting each peak in its own window leaves the tail of the other peak
in that window, and the tail pulls the fitted center: here by 0.08
cm^-1, comparable to the 0.1 cm^-1 shift error used in the examples
above, and as a systematic offset rather than random scatter. `joint=True` fits both peaks together, as two
Lorentzians on one shared baseline, over the whole range from the lower
edge of the first window to the upper edge of the second; that range
must not contain a third peak. The two fitted centers are then slightly
correlated (`center_correlation`); the inversion treats the two shifts
as independent, which is a good approximation when this number is
small. `fit_map(..., joint=True)` does the same at every pixel.

## 14. Smoothing a map that has gaps

```python
import numpy as np
import ramansep as rs

K = np.array([[-2.3, 1.1], [-0.9, -1.7], [0.4, 2.2]])   # illustrative, non-physical
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:12, 0:12]
strain = 0.002 * xx
density = 0.01 + 0.001 * yy

# One error bar per mode AND pixel (as fit_map returns them), and a
# 3 x 3 patch of pixels whose fits failed.
sig = np.array([0.03, 0.05, 0.02])[:, None, None] * rng.uniform(0.5, 2.0, (3, 12, 12))
shifts = np.einsum("mj,jhw->mhw", K, np.stack([strain, density])) \
    + rng.normal(size=(3, 12, 12)) * sig
shifts[:, 4:7, 4:7] = np.nan

r = rs.bayesian_map_inversion(K, shifts, sig, lam_strain=1000.0,
                              fill_masked=True, posterior_sigma=True)
hole = np.zeros((12, 12), bool)
hole[4:7, 4:7] = True
print(f"RMS strain error, measured pixels: {np.sqrt(np.mean((r.strain - strain)[~hole] ** 2)):.4f}")
print(f"RMS strain error, filled pixels  : {np.sqrt(np.mean((r.strain - strain)[hole] ** 2)):.4f}")
print(f"strain sigma: hole center {r.strain_sigma[5, 5]:.4f}, "
      f"measured pixels (median) {np.median(r.strain_sigma[~hole]):.4f}")
print("filled center = mean of its 4 neighbors:",
      np.isclose(r.strain[5, 5], (r.strain[4, 5] + r.strain[6, 5] + r.strain[5, 4] + r.strain[5, 6]) / 4))
```

```
RMS strain error, measured pixels: 0.0077
RMS strain error, filled pixels  : 0.0064
strain sigma: hole center 0.0197, measured pixels (median) 0.0116
filled center = mean of its 4 neighbors: True
```

`bayesian_map_inversion` accepts (since 0.12.0) one error bar per mode
and per pixel (an array of the same shape as `shifts`), such as the
`sigma1`, `sigma2` maps of `fit_map`. With `fill_masked=True`, a NaN
shift (or NaN error bar) counts as a missing measurement: it gets zero
weight, and the smoothness prior fills the gap from the neighboring
pixels. A pixel with no data at all ends up exactly at the average of
its neighbors, and its error bar is larger than that of a measured
pixel. The filled values are interpolations, not measurements; they
were accurate here because the true fields are smooth by construction.
Filling needs both smoothness weights above zero.

## 15. Calibration uncertainty with three or more modes

```python
import numpy as np
import ramansep as rs

# Three modes calibrated together on six reference states (illustrative);
# the shifts are generated from K_true with 0.1 cm^-1 noise.
K_true = np.array([[-5.1, -2.2], [-20.9, 0.0], [-8.0, -1.1]])
eps = np.array([0.0, 0.4, 0.8, 0.0, 0.3, 0.6])
rho = np.array([0.0, 0.0, 0.2, 0.9, 0.6, 0.3])
rng = np.random.default_rng(4)
ref_shifts = np.column_stack([eps, rho]) @ K_true.T + rng.normal(0, 0.1, (6, 3))
cal = rs.calibrate_lever_arms(eps, rho, ref_shifts, sigmas=0.1)

out = rs.multimode_with_calibration(cal, shifts=[-2.0, -8.0, -3.4],
                                    sigmas=[0.15, 0.10, 0.12])
print(f"strain  {float(out['strain']):.4f} %")
print(f"  error from the spectra     {float(out['strain_sigma_shifts']):.4f}")
print(f"  error from the calibration {float(out['strain_sigma_calibration']):.4f}")
print(f"  total                      {float(out['strain_sigma']):.4f}")
print(f"density {float(out['density']):.4f} x 1e13 cm^-2 +/- {float(out['density_sigma']):.4f}")
print(f"p-value of the model check: {float(out['p_value']):.2f}")
```

```
strain  0.3821 %
  error from the spectra     0.0046
  error from the calibration 0.0016
  total                      0.0049
density 0.1036 x 1e13 cm^-2 +/- 0.0642
p-value of the model check: 0.06
```

`multimode_with_calibration` is the counterpart of example 8 for any
number of modes: the weighted least-squares separation of example 4,
with the calibration's own uncertainty carried into the error bars, to
first order. With more modes than causes the derivative of the answer
with respect to a lever arm also depends on the leftover mismatch
(residual) of the fit; the docstring gives the formula, and the tests
check it against a direct numerical derivative. The chi-square check
(`chi2_map`, `p_value`) is the one of `MultiModeModel`, which treats the
lever arms as exact.

## 16. Reading a map exported by the instrument

```python
import os, tempfile
import numpy as np
import ramansep as rs
from ramansep import lorentzian

# Write an illustrative 3 x 4 map the way mapping software often exports
# it: tab-separated "x y wavenumber counts", stage positions in
# micrometers, a serpentine scan, and the wavenumber running high to low.
rng = np.random.default_rng(2)
x_um = np.array([0.0, 0.5, 1.0, 1.5])
y_um = np.array([10.0, 10.5, 11.0])
wn = np.linspace(480.0, 380.0, 401)
path = os.path.join(tempfile.mkdtemp(), "map_export.txt")
with open(path, "w") as fh:
    fh.write("#X\t#Y\t#Wave\t#Intensity\n")
    for i, y in enumerate(y_um):
        for x in (x_um if i % 2 == 0 else x_um[::-1]):
            counts = (lorentzian(wn, 404.7 + 0.4 * x, 3.0, 800.0, 50.0)
                      + lorentzian(wn, 452.0, 4.0, 500.0, 0.0)
                      + rng.normal(0.0, 3.0, wn.size))
            for w, c in zip(wn, counts):
                fh.write(f"{x}\t{y}\t{w:.2f}\t{c:.1f}\n")

wavenumber, cube, xs, ys = rs.load_map_table(path)
print("cube:", cube.shape, " axis:", wavenumber[0], "to", wavenumber[-1], "cm^-1")
print("x (um):", xs, " y (um):", ys)
fits = rs.fit_map(wavenumber, cube, (395, 415), (440, 465), ref1=404.7, ref2=452.0)
print("A'1 shift at y = 10 um (cm^-1):", " ".join(f"{v:+.2f}" for v in fits.dw1[0]))

with open(path) as fh:                           # the same file, decimal commas
    text = fh.read()
comma = os.path.join(os.path.dirname(path), "map_export_comma.txt")
with open(comma, "w") as fh:
    fh.write(text.replace(".", ","))
_, cube_c, _, _ = rs.load_map_table(comma, decimal=",")
print("decimal commas give the same cube:", np.array_equal(cube, cube_c))

with open(path) as fh:                           # a scan that stopped early
    lines = fh.readlines()
with open(path, "w") as fh:
    fh.writelines(lines[:-401])
try:
    rs.load_map_table(path)
except ValueError as err:
    print("refused:", str(err).split(";")[0])
```

```
cube: (3, 4, 401)  axis: 380.0 to 480.0 cm^-1
x (um): [0.  0.5 1.  1.5]  y (um): [10.  10.5 11. ]
A'1 shift at y = 10 um (cm^-1): -0.00 +0.20 +0.40 +0.60
decimal commas give the same cube: True
refused: the stage positions do not form a complete rectangular grid: 1 of the 3 x 4 combinations of distinct y and x values are missing (first: x = 1.5, y = 11.0)
```

Mapping software rarely writes the CSV layout of example 3. A common
plain-text export has four columns, the stage position x, the stage
position y, the wavenumber and the counts, with one line per pixel and
spectral point. `load_map_table` reads such a file in any line order
(raster or serpentine scans) and with the wavenumber running in either
direction. It rebuilds the pixel grid from the stage positions:
`cube[i, j]` is the spectrum at `x[j]`, `y[i]`, and both position
arrays increase. Columns may be separated by tabs, spaces or commas.
Lines starting with `#` and one text header line are skipped. If your
export has its columns in another order, say which with `usecols`.
A scan that is not a complete rectangle (here, one stopped before the
last pixel), a pixel with its own wavenumber axis, or a repeated point
is refused rather than padded or interpolated. Stage positions that
differ only in the last digits can be merged with `decimals=`.
`load_spectrum_table` reads a single two-column spectrum the same
way. Exports that write numbers with a decimal comma ("404,7") are read
with `decimal=","` (new in 0.17.0); the columns are then split on
semicolons if there are any, else on tabs and spaces. Without it such a
file is refused, not misread. Check that your export matches this
layout before relying on it; the package does not read vendor binary
formats.

## 17. Calibrating when the starting state is unknown

```python
import numpy as np
import ramansep as rs

# A stage + gate calibration (illustrative). Strain (%) and electron
# density (1e13 cm^-2) are known only relative to the starting state, and
# the peak positions are absolute frequencies (cm^-1).
eps = np.array([0.0, 0.2, 0.4, 0.6, 0.0, 0.3, 0.1])
rho = np.array([0.0, 0.0, 0.0, 0.1, 0.8, 0.5, 1.1])
K_true = np.array([[-5.1, -2.2], [-20.9, 0.0]])
start = np.array([403.6, 451.1])        # the starting state: unknown in practice
rng = np.random.default_rng(2)
freq = start + np.column_stack([eps, rho]) @ K_true.T + rng.normal(0, 0.1, (7, 2))

np.set_printoptions(precision=2, suppress=True)
old = rs.calibrate_lever_arms(eps, rho, freq - [403.0, 452.0], sigmas=0.1)
print("through zero, shifts from 403.0 and 452.0 cm^-1:\n", old.K)
print("  chi2 / dof:", old.chi2 / old.chi2_dof)
new = rs.calibrate_lever_arms(eps, rho, freq, sigmas=0.1, fit_offset=True)
print("with a fitted offset per mode:\n", new.K)
print("  error bars:\n", new.K_sigma)
print("  chi2 / dof:", new.chi2 / new.chi2_dof)
print("  starting frequencies:", new.offset, "+/-", new.offset_sigma)
print("planned error bars:", rs.plan_calibration(eps, rho, 0.1, fit_offset=True)["K_sigma"])
```

```
through zero, shifts from 403.0 and 452.0 cm^-1:
 [[ -3.8   -1.67]
 [-22.62  -0.87]]
  chi2 / dof: [13.5  34.69]
with a fitted offset per mode:
 [[ -5.05  -2.23]
 [-20.57   0.03]]
  error bars:
 [[0.2 0.1]
 [0.2 0.1]]
  chi2 / dof: [0.95 1.35]
  starting frequencies: [403.63 450.98] +/- [0.08 0.08]
planned error bars: [0.2 0.1]
```

In a real calibration, the stage reports strain relative to where it
started and the gate reports charge relative to the starting voltage.
The starting strain and doping of the flake, and so the pristine
frequencies, are unknown. The fit of example 6 goes through zero and
needs them. Here the shifts were measured from guessed references
(403.0 and 452.0 cm^-1, both off), and the lever arms come out wrong
by up to 1.7 cm^-1 per percent. The fit itself says so: chi2 / dof is
far above 1. With `fit_offset=True` each mode gets one more free
parameter, a constant offset (the shift at the calibration's own
zero). The lever arms then depend only on how the shifts change
between the reference states, and they come out within two error
bars of the true values, with chi2 / dof near 1. The offset is reported with its error
bar, but it is not the pristine frequency, and the inversions do not
use it. The error bars of the lever arms already include the
uncertainty of the offset, so `separation_with_calibration` and
`multimode_with_calibration` take the result as it is. The price of
the extra parameter: the reference states must not lie on any one
straight line (not only a line through zero), and the fit needs one
more reference point. `plan_calibration` and `repeats_for_sigma` take
`fit_offset=True` too, so the error bars can be planned in advance.

## 18. Error bars when the noise grows with the counts

```python
import numpy as np
import ramansep as rs

# 300 repeats of one illustrative peak (404 cm^-1, FWHM 6 cm^-1, 400 counts
# high on a 30-count background) with shot noise: Poisson counts.
x = np.linspace(380.0, 430.0, 201)
clean = rs.lorentzian(x, 404.0, 6.0, 400.0, 30.0)
rng = np.random.default_rng(3)
spectra = rng.poisson(clean, (300, x.size)).astype(float)

centers, err_constant, err_varying = [], [], []
for y in spectra:
    fit = rs.fit_lorentzian(x, y)                       # default error bars
    centers.append(fit.center)
    err_constant.append(fit.center_sigma)
    err_varying.append(rs.fit_lorentzian(x, y, noise="varying").center_sigma)

print(f"actual scatter of the center: {np.std(centers, ddof=1):.4f} cm^-1")
print(f'error bar, noise="constant":  {np.median(err_constant):.4f} cm^-1')
print(f'error bar, noise="varying":   {np.median(err_varying):.4f} cm^-1')
```

```
actual scatter of the center: 0.0405 cm^-1
error bar, noise="constant":  0.0239 cm^-1
error bar, noise="varying":   0.0388 cm^-1
```

With shot noise, the noise at each spectral point grows with the
counts there, so the points on the peak are noisier than the points on
the background. The default error bars (`noise="constant"`) assume one
noise level for the whole window. That level is set mostly by the
quiet background, so the error bar of the center comes out too small:
here 0.024 cm^-1 against an actual scatter of 0.041 cm^-1.
`noise="varying"` (new in 0.14.0) computes the error bars without that
assumption, with the "sandwich" estimate of H. White, Econometrica 48,
817 (1980), and matches the scatter. The fitted values are the same
with either setting; only the error bars change. `fit_two_modes`,
`fit_map` and (since 0.16.0) `fit_voigt` take `noise` too. For a Voigt
peak with the same kind of shot noise, the default error bar of the
center is too small by a factor of 1.6 in the tests. On spectra whose
noise is the same everywhere, the two settings agree on average (the
tests check both cases).

## 19. Correlated errors with three or more peaks

```python
import numpy as np
import ramansep as rs

# The lever arms and shift errors of example 4 (rows A'1, 2LA(M) and the
# invented mode X); the errors of A'1 and X are correlated (illustrative).
K = np.array([[-5.1, -2.2],
              [-20.9, 0.0],
              [-8.0, -1.1]])
sig = np.array([0.15, 0.10, 0.12])               # cm^-1
R = np.array([[1.0, 0.0, 0.6],
              [0.0, 1.0, 0.0],
              [0.6, 0.0, 1.0]])                  # correlation matrix

# A uniform 40 x 40 map (strain 0.1 %, density 0.3 x 1e13 cm^-2) measured
# with noise of that correlation, drawn through a Cholesky factor.
mm = rs.MultiModeModel(K, mode_names=["A'1", "2LA(M)", "X"])
rng = np.random.default_rng(5)
noise = np.linalg.cholesky(np.diag(sig) @ R @ np.diag(sig)) @ rng.standard_normal((3, 1600))
clean = mm.forward(np.full((40, 40), 0.1), np.full((40, 40), 0.3))
shifts = [s + e.reshape(40, 40) for s, e in zip(clean, noise)]

for name, corr in (("independent", None), ("correlated ", {(0, 2): 0.6})):
    res = mm.invert(shifts, sigmas=sig, shift_correlation=corr)
    print(f"{name}: density error bar {res.density_sigma[0, 0]:.4f}, "
          f"actual spread {res.density.std(ddof=1):.4f}, "
          f"p < 0.05 at {(res.p_value < 0.05).mean():.1%} of the pixels")
```

```
independent: density error bar 0.0604, actual spread 0.0717, p < 0.05 at 0.7% of the pixels
correlated : density error bar 0.0691, actual spread 0.0677, p < 0.05 at 5.2% of the pixels
```

Two peaks fitted together share spectral points, so the errors of
their shifts are correlated (example 13 and the second
[tutorial](tutorials.md)). With two peaks, `SeparationModel` takes that
correlation; since 0.16.0 `MultiModeModel` takes it too, for any number
of peaks. Treating correlated errors as independent does two things
here. The density error bar comes out too small (0.060 against an
actual spread of 0.072), and the model check loses its calibration:
only 0.7 % of the pixels get p < 0.05, where 5 % should, so a real
problem would be harder to see. With `shift_correlation` the estimate
uses the full covariance of the shift errors (generalized least
squares). Its error bar matches the spread, about 5 % of the p-values
fall below 0.05, and the estimate itself scatters less (0.068 against
0.072). The correlation can be one matrix for the map, one matrix per
pixel, or a dict of mode pairs: after a joint fit of the first two
peaks, `shift_correlation={(0, 1): fits.shift_correlation}`.
`ThreeCauseModel` and `multimode_with_calibration` take it as well.

## 20. How much smoothing do the data support?

```python
import numpy as np
import ramansep as rs

K = np.array([[-2.3, 1.1], [-0.9, -1.7], [0.4, 2.2]])   # illustrative, non-physical
sig = np.array([0.03, 0.05, 0.02])                      # cm^-1

# A smooth illustrative truth on a 40 x 40 map, measured with noise.
yy, xx = np.mgrid[0:40, 0:40]
strain = 0.01 * np.sin(xx / 6.0) + 0.0005 * yy
density = 0.01 + 0.005 * np.cos(yy / 5.0)
rng = np.random.default_rng(7)
shifts = np.einsum("mj,jhw->mhw", K, np.stack([strain, density])) \
    + rng.normal(size=(3, 40, 40)) * sig[:, None, None]

best = rs.choose_smoothing(K, shifts, sig, separate=True)
print(f"chosen: lam_strain {best.lam_strain:.3g}, lam_density {best.lam_density:.3g}")
for f in (0.0, 0.1, 1.0, 10.0):
    r = rs.bayesian_map_inversion(K, shifts, sig, f * best.lam_strain, f * best.lam_density)
    print(f"{f:4} x chosen: RMS error strain {np.sqrt(np.mean((r.strain - strain) ** 2)):.5f}, "
          f"density {np.sqrt(np.mean((r.density - density) ** 2)):.5f}")

flat = np.einsum("mj,j->m", K, [0.01, 0.02])[:, None, None] \
    + rng.normal(size=(3, 40, 40)) * sig[:, None, None]
c = rs.choose_smoothing(K, flat, sig)
print("uniform truth: at the upper end of the search:", c.at_upper_bound)
```

```
chosen: lam_strain 2.23e+04, lam_density 6.99e+04
 0.0 x chosen: RMS error strain 0.01228, density 0.00823
 0.1 x chosen: RMS error strain 0.00639, density 0.00366
 1.0 x chosen: RMS error strain 0.00247, density 0.00143
10.0 x chosen: RMS error strain 0.00347, density 0.00223
uniform truth: at the upper end of the search: True
```

`choose_smoothing` (new in 0.17.0) picks the smoothness weights of
example 5 from the data. It reads the smoothness prior as a probability
for the fields and the shift errors as Gaussian with the stated error
bars, integrates the unknown fields out, and keeps the weights under
which the measured shifts are most probable (their "evidence"; the
method of D. J. C. MacKay, Neural Computation 4, 415 (1992)).
`bayesian_log_evidence` gives that number for any pair of weights.
Here the chosen weights give the smallest error of the four settings
tried: ten times less smoothing leaves more noise, ten times more blurs
the real variation. When the truth does not vary at all, the evidence
keeps growing up to the end of the searched range, and the result says
so (`at_upper_bound`); the weight returned then means only "smooth as
much as you like". The choice is only as good as two assumptions that
the package cannot check: the error bars must be right (too small error
bars make noise look like structure, and the chosen weight comes out
too small), and the fields must change gradually. A field with sharp
steps (an edge, a grain boundary) gets a compromise weight that blurs
the steps. The tests check the evidence against an independent dense
calculation, and that on maps drawn from the prior the weights are
found without bias.

## 21. Smoothing with correlated errors

```python
import numpy as np
import ramansep as rs

# Lever arms and shift errors of example 4 (rows A'1, 2LA(M) and the
# invented mode X); the errors of A'1 and X are correlated, as in example 19.
K = np.array([[-5.1, -2.2], [-20.9, 0.0], [-8.0, -1.1]])
sig = np.array([0.15, 0.10, 0.12])
R = np.array([[1.0, 0.0, 0.6], [0.0, 1.0, 0.0], [0.6, 0.0, 1.0]])

# A smooth illustrative truth on a 30 x 30 map, with correlated noise.
yy, xx = np.mgrid[0:30, 0:30]
strain = 0.1 + 0.05 * np.sin(xx / 5.0)
density = 0.3 + 0.2 * np.cos(yy / 6.0)
rng = np.random.default_rng(8)
noise = np.linalg.cholesky(np.diag(sig) @ R @ np.diag(sig)) @ rng.standard_normal((3, 900))
shifts = np.einsum("mj,jhw->mhw", K, np.stack([strain, density])) + noise.reshape(3, 30, 30)

for name, corr in (("independent", None), ("correlated ", R)):
    c = rs.choose_smoothing(K, shifts, sig, separate=True, shift_correlation=corr)
    r = rs.bayesian_map_inversion(K, shifts, sig, c.lam_strain, c.lam_density,
                                  posterior_sigma=True, shift_correlation=corr)
    err = r.density - density
    print(f"{name}: density RMS error {np.sqrt(np.mean(err ** 2)):.4f}, "
          f"mean error bar {r.density_sigma.mean():.4f}, "
          f"within 2 error bars {np.mean(np.abs(err) < 2 * r.density_sigma):.0%}")
```

```
independent: density RMS error 0.0328, mean error bar 0.0376, within 2 error bars 98%
correlated : density RMS error 0.0237, mean error bar 0.0362, within 2 error bars 100%
```

`bayesian_map_inversion` and `choose_smoothing` take
`shift_correlation` (new in 0.17.0), in the forms `MultiModeModel`
takes (example 19). The data term of each pixel then uses the full
covariance of its shift errors, so at `lam = 0` the result is the
per-pixel one of `MultiModeModel` with the same correlation. Here
treating the errors as independent gives a density map whose error is
about 40 % larger. The error bars of both runs are larger than the
actual error on this map, because the truth is smoother than a
typical field of the prior; they are the error bars of the Bayesian
model, not a promise about one map.

## 22. Two overlapping Voigt peaks

```python
import numpy as np
import ramansep as rs
from ramansep.fitting import voigt

# Two overlapping peaks whose shape is a Voigt profile (a Lorentzian
# broadened by a Gaussian instrument response; illustrative widths),
# at known positions 385 and 404 cm^-1, no noise.
x = np.linspace(360.0, 430.0, 561)
y = (voigt(x, 385.0, 1.5, 1.2, 1000.0) + voigt(x, 404.0, 1.3, 1.5, 1500.0)
     + 50.0)
win1, win2 = (370, 394), (396, 420)
for label, kw in (("Voigt, separate windows", dict(profile="voigt")),
                  ("Lorentzian, joint", dict(joint=True)),
                  ("Voigt, joint", dict(profile="voigt", joint=True))):
    dw1, dw2, s1, s2, f1, f2 = rs.fit_two_modes(x, y, win1, win2, ref1=385.0,
                                                ref2=404.0, **kw)
    print(f"{label:24s}: dw1 {dw1:+.4f}  dw2 {dw2:+.4f} cm^-1")
print(f"joint Voigt widths of peak 1: Gaussian FWHM {f1.gaussian_fwhm:.3f}, "
      f"Lorentzian FWHM {f1.lorentzian_fwhm:.3f} cm^-1")
```

```
Voigt, separate windows : dw1 +0.0239  dw2 -0.0080 cm^-1
Lorentzian, joint       : dw1 -0.0227  dw2 +0.0138 cm^-1
Voigt, joint            : dw1 +0.0000  dw2 +0.0000 cm^-1
joint Voigt widths of peak 1: Gaussian FWHM 3.532, Lorentzian FWHM 2.400 cm^-1
```

When the instrument response broadens the peaks, their shape is a
Voigt profile, and two overlapping peaks need both fixes at once: the
right shape and a joint fit. Fitted alone in its window, each Voigt
peak is pulled by the other's tail; fitted jointly as Lorentzians, the
wrong shape pulls the centers the other way. With `profile="voigt"` and
`joint=True` (new in 0.18.0) both peaks are fitted together as Voigt
profiles on a shared baseline (constant or `baseline="linear"`), and
the centers come out exact on noiseless data. The fit reports the
correlation of the two centers (`center_correlation`) and takes
`noise="varying"` for shot noise, as the joint Lorentzian fit does.
